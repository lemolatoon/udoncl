#include <udontokenizers.h>

#define UDONTOKENIZERS_REPLACEMENT_CHARACTER 0xfffd
#define UDONTOKENIZERS_UNBOUNDED 0x7fffffff

/* Encoder phases. Text is accepted only in the first one. */
#define UDONTOKENIZERS_PHASE_TEXT 0
#define UDONTOKENIZERS_PHASE_LINK 1
#define UDONTOKENIZERS_PHASE_MERGE 2
#define UDONTOKENIZERS_PHASE_EMIT 3
#define UDONTOKENIZERS_PHASE_FINISHED 4
/* Normalizing the appended text (models with a normalizer). */
#define UDONTOKENIZERS_PHASE_NORMALIZE 5
/* The text is symbols; the pre-tokenizer's last piece ends. */
#define UDONTOKENIZERS_PHASE_END_TEXT 6
/* Byte symbols become tokens, the last of each piece with the BPE
 * end_of_word_suffix (models with one). */
#define UDONTOKENIZERS_PHASE_SUFFIX 7

/* ByteLevel split scanner states (udontokenizers_encoder_t.split_state).
 * Each state is the part of the current piece seen so far. */
#define UDONTOKENIZERS_SPLIT_START 0       /* the next character starts one */
#define UDONTOKENIZERS_SPLIT_APOSTROPHE 1  /* ' at a piece start */
#define UDONTOKENIZERS_SPLIT_CONTRACTION 2 /* 'r, 'v or 'l; value = wanted */
#define UDONTOKENIZERS_SPLIT_OTHER 3       /* one other character */
#define UDONTOKENIZERS_SPLIT_OTHERS 4      /* other characters */
#define UDONTOKENIZERS_SPLIT_NEWLINES 5    /* others, then newlines */
#define UDONTOKENIZERS_SPLIT_LETTERS 6     /* letters after a prefix */
#define UDONTOKENIZERS_SPLIT_NUMBERS 7     /* value = numbers so far */
#define UDONTOKENIZERS_SPLIT_SPACES 8      /* a run of spaces and newlines */

/* A symbol that starts a pre-tokenizer piece carries this bit, so no merge
 * joins it to the symbol before it. Token IDs stay below it. */
#define UDONTOKENIZERS_PIECE_START 0x40000000
#define UDONTOKENIZERS_TOKEN_MASK 0x3fffffff

/* Workspace layout for a symbol capacity of n words per array:
 *   [0, n)   symbols: a token ID, or -1 - ID for an added token, which never
 *            merges and therefore separates BPE segments; ByteLevel piece
 *            starts add UDONTOKENIZERS_PIECE_START
 *   [n, 2n)  previous live symbol, -1 at the start
 *   [2n, 3n) next live symbol, -1 at the end
 *   [3n, 4n) merge table index of the pair starting at a symbol, or -1
 *   [4n, 6n) binary min-heap of (rank << position_bits) | position
 * A heap entry is stale when its symbol no longer starts a pair of that rank.
 * Every live mergeable pair always has an entry, so the smallest valid entry
 * is the lowest-ranked, leftmost pair: the pair Hugging Face merges next. */

static int32_t scalar_token(const udontokenizers_model_t *model,
                            uint32_t scalar) {
  /* Unicode scalars are below 2^31, so signed comparison is exact. */
  const int32_t *values = (const int32_t *)model->scalar_values;
  int32_t wanted = (int32_t)scalar;
  int32_t count = model->scalar_count;
  int32_t begin = 0;
  int32_t end = count;
  while (begin != end) {
    int32_t middle = begin + ((end - begin) >> 1);
    if (values[middle] < wanted)
      begin = middle + 1;
    else
      end = middle;
  }
  if (begin < count && values[begin] == wanted)
    return model->scalar_token_ids[begin];
  return -1;
}

static udontokenizersStatus_t append_symbol(udontokenizers_encoder_t *encoder,
                                            int32_t *workspace,
                                            int32_t symbol) {
  int32_t count = encoder->count;
  if (count >= encoder->capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  workspace[count] = symbol;
  encoder->count = count + 1;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static udontokenizersStatus_t
append_fallback(const udontokenizers_model_t *model,
                udontokenizers_encoder_t *encoder, int32_t *workspace,
                uint32_t scalar) {
  uint8_t bytes[4];
  int32_t length;
  int32_t index;
  if (scalar <= 0x7f) {
    bytes[0] = (uint8_t)scalar;
    length = 1;
  } else if (scalar <= 0x7ff) {
    bytes[0] = (uint8_t)(0xc0 | (scalar >> 6));
    bytes[1] = (uint8_t)(0x80 | (scalar & 0x3f));
    length = 2;
  } else if (scalar <= 0xffff) {
    bytes[0] = (uint8_t)(0xe0 | (scalar >> 12));
    bytes[1] = (uint8_t)(0x80 | ((scalar >> 6) & 0x3f));
    bytes[2] = (uint8_t)(0x80 | (scalar & 0x3f));
    length = 3;
  } else {
    bytes[0] = (uint8_t)(0xf0 | (scalar >> 18));
    bytes[1] = (uint8_t)(0x80 | ((scalar >> 12) & 0x3f));
    bytes[2] = (uint8_t)(0x80 | ((scalar >> 6) & 0x3f));
    bytes[3] = (uint8_t)(0x80 | (scalar & 0x3f));
    length = 4;
  }
  /* With an end_of_word_suffix the symbols are the bytes until the pieces
   * are known (UDONTOKENIZERS_PHASE_SUFFIX). */
  for (index = 0; index < length; ++index) {
    udontokenizersStatus_t status =
        append_symbol(encoder, workspace,
                      model->end_of_word_byte_token_ids
                          ? (int32_t)bytes[index]
                          : model->byte_token_ids[bytes[index]]);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return status;
  }
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static udontokenizersStatus_t append_scalar(const udontokenizers_model_t *model,
                                            udontokenizers_encoder_t *encoder,
                                            int32_t *workspace,
                                            uint32_t scalar) {
  int32_t token = scalar_token(model, scalar);
  return token >= 0 ? append_symbol(encoder, workspace, token)
                    : append_fallback(model, encoder, workspace, scalar);
}

static int32_t find_merge(const int32_t *lefts, const int32_t *rights,
                          int32_t merge_count, const int32_t *slots,
                          int32_t mask, int32_t multiplier, int32_t left,
                          int32_t right) {
  int32_t begin = 0;
  int32_t end = merge_count;
  if (slots) {
    int32_t slot =
        (int32_t)(((uint32_t)left * (uint32_t)multiplier + (uint32_t)right) &
                  (uint32_t)mask);
    int32_t probes;
    for (probes = 0; probes <= mask; ++probes) {
      int32_t merge = slots[slot];
      if (merge < 0)
        return -1;
      if (lefts[merge] == left && rights[merge] == right)
        return merge;
      slot = (slot + 1) & mask;
    }
    return -1;
  }
  /* `begin != end` keeps the halving an arithmetic shift, which costs one
   * Udon instruction sequence instead of an emulated logical shift. */
  while (begin != end) {
    int32_t middle = begin + ((end - begin) >> 1);
    int32_t candidate_left = lefts[middle];
    if (candidate_left < left ||
        (candidate_left == left && rights[middle] < right))
      begin = middle + 1;
    else
      end = middle;
  }
  if (begin < merge_count && lefts[begin] == left && rights[begin] == right)
    return begin;
  return -1;
}

static int32_t split_class(const udontokenizers_model_t *model,
                           uint32_t scalar);

/* Normalizer. */

#define UDONTOKENIZERS_HANGUL_S_BASE 0xac00
#define UDONTOKENIZERS_HANGUL_L_BASE 0x1100
#define UDONTOKENIZERS_HANGUL_V_BASE 0x1161
#define UDONTOKENIZERS_HANGUL_T_BASE 0x11a7
#define UDONTOKENIZERS_HANGUL_L_COUNT 19
#define UDONTOKENIZERS_HANGUL_V_COUNT 21
#define UDONTOKENIZERS_HANGUL_T_COUNT 28
#define UDONTOKENIZERS_HANGUL_N_COUNT 588
#define UDONTOKENIZERS_HANGUL_S_COUNT 11172
#define UDONTOKENIZERS_NO_STARTER_CLASS 256

static int32_t valid_normalizer(const udontokenizers_model_t *model) {
  int32_t flags = model->normalizer_flags;
  if (flags &
      ~(UDONTOKENIZERS_NORMALIZER_NFC | UDONTOKENIZERS_NORMALIZER_WHITESPACE |
        UDONTOKENIZERS_NORMALIZER_LOWERCASE))
    return 0;
  if (flags && (model->normalizer_prepend_scalar != -1 ||
                model->normalizer_replace_from_scalar != -1))
    return 0;
  if ((flags & UDONTOKENIZERS_NORMALIZER_NFC) &&
      (model->nfc_decomposition_count < 0 || model->nfc_class_count < 0 ||
       model->nfc_composition_count < 0 ||
       (model->nfc_decomposition_count && (!model->nfc_decomposition_scalars ||
                                           !model->nfc_decomposition_offsets ||
                                           !model->nfc_decomposition_values)) ||
       (model->nfc_class_count &&
        (!model->nfc_class_scalars || !model->nfc_class_values)) ||
       (model->nfc_composition_count &&
        (!model->nfc_composition_firsts || !model->nfc_composition_seconds ||
         !model->nfc_composition_results))))
    return 0;
  if ((flags & UDONTOKENIZERS_NORMALIZER_WHITESPACE) &&
      (model->split_class_count <= 0 || !model->split_class_starts ||
       !model->split_class_values || model->split_class_starts[0] != 0 ||
       model->normalizer_whitespace_length < 0 ||
       (model->normalizer_whitespace_length &&
        !model->normalizer_whitespace_code_units)))
    return 0;
  if ((flags & UDONTOKENIZERS_NORMALIZER_LOWERCASE) &&
      (model->lowercase_count < 0 ||
       (model->lowercase_count &&
        (!model->lowercase_scalars || !model->lowercase_offsets ||
         !model->lowercase_values))))
    return 0;
  return 1;
}

/* Index of `wanted` in an ascending table, or -1. */
static int32_t find_scalar(const int32_t *values, int32_t count,
                           int32_t wanted) {
  int32_t begin = 0;
  int32_t end = count;
  while (begin != end) {
    int32_t middle = begin + ((end - begin) >> 1);
    if (values[middle] < wanted)
      begin = middle + 1;
    else
      end = middle;
  }
  return begin < count && values[begin] == wanted ? begin : -1;
}

static int32_t combining_class(const udontokenizers_model_t *model,
                               int32_t scalar) {
  int32_t index =
      find_scalar(model->nfc_class_scalars, model->nfc_class_count, scalar);
  return index >= 0 ? model->nfc_class_values[index] : 0;
}

/* The primary composite of (first, second), or -1. */
static int32_t compose_pair(const udontokenizers_model_t *model, int32_t first,
                            int32_t second) {
  const int32_t *firsts = model->nfc_composition_firsts;
  const int32_t *seconds = model->nfc_composition_seconds;
  int32_t count = model->nfc_composition_count;
  int32_t begin = 0;
  int32_t end = count;
  if (first >= UDONTOKENIZERS_HANGUL_L_BASE &&
      first < UDONTOKENIZERS_HANGUL_L_BASE + UDONTOKENIZERS_HANGUL_L_COUNT &&
      second >= UDONTOKENIZERS_HANGUL_V_BASE &&
      second < UDONTOKENIZERS_HANGUL_V_BASE + UDONTOKENIZERS_HANGUL_V_COUNT)
    return UDONTOKENIZERS_HANGUL_S_BASE +
           ((first - UDONTOKENIZERS_HANGUL_L_BASE) *
                UDONTOKENIZERS_HANGUL_V_COUNT +
            second - UDONTOKENIZERS_HANGUL_V_BASE) *
               UDONTOKENIZERS_HANGUL_T_COUNT;
  if (first >= UDONTOKENIZERS_HANGUL_S_BASE &&
      first < UDONTOKENIZERS_HANGUL_S_BASE + UDONTOKENIZERS_HANGUL_S_COUNT &&
      (first - UDONTOKENIZERS_HANGUL_S_BASE) % UDONTOKENIZERS_HANGUL_T_COUNT ==
          0 &&
      second > UDONTOKENIZERS_HANGUL_T_BASE &&
      second < UDONTOKENIZERS_HANGUL_T_BASE + UDONTOKENIZERS_HANGUL_T_COUNT)
    return first + second - UDONTOKENIZERS_HANGUL_T_BASE;
  while (begin != end) {
    int32_t middle = begin + ((end - begin) >> 1);
    if (firsts[middle] < first ||
        (firsts[middle] == first && seconds[middle] < second))
      begin = middle + 1;
    else
      end = middle;
  }
  if (begin < count && firsts[begin] == first && seconds[begin] == second)
    return model->nfc_composition_results[begin];
  return -1;
}

static void normalizer_reset(udontokenizers_encoder_t *state) {
  state->nfc_count = 0;
  state->nfc_starter = -1;
  state->nfc_last_class = UDONTOKENIZERS_NO_STARTER_CLASS;
  state->nfc_pending = 0;
  state->normalized_space_run = 0;
}

/* Appends one code point of the reordered decomposition to the composed
 * text: it joins the last starter when nothing blocks it. */
static udontokenizersStatus_t nfc_compose(const udontokenizers_model_t *model,
                                          udontokenizers_encoder_t *state,
                                          int32_t *composed, int32_t capacity,
                                          int32_t scalar, int32_t kind) {
  int32_t starter = state->nfc_starter;
  int32_t last = state->nfc_last_class;
  int32_t count = state->nfc_count;
  if (starter >= 0 && (last == 0 || last < kind)) {
    int32_t result = compose_pair(model, composed[starter], scalar);
    if (result >= 0) {
      composed[starter] = result;
      return UDONTOKENIZERS_STATUS_SUCCESS;
    }
  }
  if (count >= capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  if (!kind)
    state->nfc_starter = count;
  state->nfc_last_class = kind;
  composed[count] = scalar;
  state->nfc_count = count + 1;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

/* Composes the waiting non-starters, which are already in class order. */
static udontokenizersStatus_t nfc_flush(const udontokenizers_model_t *model,
                                        udontokenizers_encoder_t *state,
                                        int32_t *composed, int32_t capacity,
                                        const int32_t *pending) {
  int32_t index;
  int32_t count = state->nfc_pending;
  state->nfc_pending = 0;
  for (index = 0; index < count; ++index) {
    udontokenizersStatus_t status =
        nfc_compose(model, state, composed, capacity, pending[index],
                    combining_class(model, pending[index]));
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return status;
  }
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

/* Feeds one code point of the canonical decomposition. A non-starter waits,
 * inserted after every waiting one of the same or a lower class; a starter
 * composes the waiting ones and then itself. */
static udontokenizersStatus_t
nfc_feed(const udontokenizers_model_t *model, udontokenizers_encoder_t *state,
         int32_t *composed, int32_t capacity, int32_t *pending,
         int32_t pending_capacity, int32_t scalar) {
  int32_t kind = combining_class(model, scalar);
  int32_t index;
  udontokenizersStatus_t status;
  if (!kind) {
    status = nfc_flush(model, state, composed, capacity, pending);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return status;
    return nfc_compose(model, state, composed, capacity, scalar, 0);
  }
  index = state->nfc_pending;
  if (index >= pending_capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  while (index > 0 && combining_class(model, pending[index - 1]) > kind) {
    pending[index] = pending[index - 1];
    --index;
  }
  pending[index] = scalar;
  ++state->nfc_pending;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

/* Adds one character of the text to the composed text: its canonical
 * decomposition through the reordering and composition with NFC, else the
 * character itself. */
static udontokenizersStatus_t
normalizer_append(const udontokenizers_model_t *model,
                  udontokenizers_encoder_t *state, int32_t *composed,
                  int32_t capacity, int32_t *pending, int32_t pending_capacity,
                  int32_t scalar) {
  int32_t index;
  int32_t begin;
  int32_t end;
  udontokenizersStatus_t status;
  if (!(model->normalizer_flags & UDONTOKENIZERS_NORMALIZER_NFC)) {
    if (state->nfc_count >= capacity)
      return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
    composed[state->nfc_count++] = scalar;
    return UDONTOKENIZERS_STATUS_SUCCESS;
  }
  if (scalar >= UDONTOKENIZERS_HANGUL_S_BASE &&
      scalar < UDONTOKENIZERS_HANGUL_S_BASE + UDONTOKENIZERS_HANGUL_S_COUNT) {
    int32_t offset = scalar - UDONTOKENIZERS_HANGUL_S_BASE;
    int32_t trailing = offset % UDONTOKENIZERS_HANGUL_T_COUNT;
    status = nfc_feed(
        model, state, composed, capacity, pending, pending_capacity,
        UDONTOKENIZERS_HANGUL_L_BASE + offset / UDONTOKENIZERS_HANGUL_N_COUNT);
    if (status == UDONTOKENIZERS_STATUS_SUCCESS)
      status =
          nfc_feed(model, state, composed, capacity, pending, pending_capacity,
                   UDONTOKENIZERS_HANGUL_V_BASE +
                       offset % UDONTOKENIZERS_HANGUL_N_COUNT /
                           UDONTOKENIZERS_HANGUL_T_COUNT);
    if (status == UDONTOKENIZERS_STATUS_SUCCESS && trailing)
      status =
          nfc_feed(model, state, composed, capacity, pending, pending_capacity,
                   UDONTOKENIZERS_HANGUL_T_BASE + trailing);
    return status;
  }
  index = find_scalar(model->nfc_decomposition_scalars,
                      model->nfc_decomposition_count, scalar);
  if (index < 0)
    return nfc_feed(model, state, composed, capacity, pending, pending_capacity,
                    scalar);
  begin = model->nfc_decomposition_offsets[index];
  end = model->nfc_decomposition_offsets[index + 1];
  for (; begin < end; ++begin) {
    status = nfc_feed(model, state, composed, capacity, pending,
                      pending_capacity, model->nfc_decomposition_values[begin]);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return status;
  }
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

/* Ends the composed text: the last waiting non-starters compose. */
static udontokenizersStatus_t
normalizer_finish(const udontokenizers_model_t *model,
                  udontokenizers_encoder_t *state, int32_t *composed,
                  int32_t capacity, const int32_t *pending) {
  if (!(model->normalizer_flags & UDONTOKENIZERS_NORMALIZER_NFC))
    return UDONTOKENIZERS_STATUS_SUCCESS;
  return nfc_flush(model, state, composed, capacity, pending);
}

static udontokenizersStatus_t put_unit(int32_t *output, int32_t capacity,
                                       int32_t *count, int32_t unit) {
  if (*count >= capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  output[(*count)++] = unit;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static udontokenizersStatus_t put_scalar(int32_t *output, int32_t capacity,
                                         int32_t *count, int32_t scalar) {
  udontokenizersStatus_t status;
  if (scalar < 0x10000)
    return put_unit(output, capacity, count, scalar);
  scalar -= 0x10000;
  status = put_unit(output, capacity, count, 0xd800 + (scalar >> 10));
  if (status != UDONTOKENIZERS_STATUS_SUCCESS)
    return status;
  return put_unit(output, capacity, count, 0xdc00 + (scalar & 0x3ff));
}

/* Writes one composed code point as UTF-16 after the whitespace replacement
 * and the lowercase mapping. */
static udontokenizersStatus_t
normalizer_emit(const udontokenizers_model_t *model,
                udontokenizers_encoder_t *state, int32_t scalar,
                int32_t *output, int32_t capacity, int32_t *count) {
  int32_t flags = model->normalizer_flags;
  int32_t index;
  int32_t end;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (flags & UDONTOKENIZERS_NORMALIZER_WHITESPACE) {
    int32_t kind = split_class(model, (uint32_t)scalar);
    if (kind == UDONTOKENIZERS_SPLIT_CLASS_SPACE ||
        kind == UDONTOKENIZERS_SPLIT_CLASS_NEWLINE) {
      if (!state->normalized_space_run)
        for (index = 0; status == UDONTOKENIZERS_STATUS_SUCCESS &&
                        index < model->normalizer_whitespace_length;
             ++index)
          status = put_unit(output, capacity, count,
                            model->normalizer_whitespace_code_units[index]);
      state->normalized_space_run = 1;
      return status;
    }
    state->normalized_space_run = 0;
  }
  if (flags & UDONTOKENIZERS_NORMALIZER_LOWERCASE) {
    index =
        find_scalar(model->lowercase_scalars, model->lowercase_count, scalar);
    if (index >= 0) {
      end = model->lowercase_offsets[index + 1];
      for (index = model->lowercase_offsets[index];
           status == UDONTOKENIZERS_STATUS_SUCCESS && index < end; ++index)
        status =
            put_scalar(output, capacity, count, model->lowercase_values[index]);
      return status;
    }
  }
  return put_scalar(output, capacity, count, scalar);
}

static int32_t valid_model(const udontokenizers_model_t *model) {
  if (model->scalar_count < 0 || model->merge_count < 0 ||
      !model->scalar_values || !model->scalar_token_ids ||
      (model->merge_count &&
       (!model->merge_left_token_ids || !model->merge_right_token_ids ||
        !model->merge_result_token_ids || !model->merge_ranks)) ||
      (model->merge_hash_slots &&
       (model->merge_hash_mask < 0 || model->merge_hash_multiplier <= 0 ||
        (model->merge_hash_mask & (model->merge_hash_mask + 1)) != 0)) ||
      !model->byte_token_ids || model->normalizer_prepend_scalar < -1 ||
      model->normalizer_replace_from_scalar < -1 ||
      model->normalizer_replace_to_scalar < -1 ||
      model->normalizer_prepend_scalar > 0x10ffff ||
      model->normalizer_replace_from_scalar > 0x10ffff ||
      model->normalizer_replace_to_scalar > 0x10ffff ||
      (model->normalizer_replace_from_scalar >= 0 &&
       model->normalizer_replace_to_scalar < 0) ||
      model->bos_token_id < -1 || model->added_token_count < 0 ||
      model->special_suffix_token_count < 0 ||
      (model->special_suffix_token_count && !model->special_suffix_token_ids) ||
      (model->added_token_count &&
       (!model->added_token_ids || !model->added_token_offsets ||
        !model->added_token_code_units)))
    return 0;
  if (!valid_normalizer(model) ||
      (model->end_of_word_byte_token_ids &&
       model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_NONE))
    return 0;
  if (model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_BYTE_LEVEL_SPLIT ||
      model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_BYTE_LEVEL_WORDS)
    return model->split_class_count > 0 && model->split_class_starts &&
           model->split_class_values && model->split_class_starts[0] == 0 &&
           model->split_fold_count >= 0 &&
           (!model->split_fold_count ||
            (model->split_fold_scalars && model->split_fold_masks)) &&
           model->normalizer_prepend_scalar == -1 &&
           model->normalizer_replace_from_scalar == -1;
  return model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_NONE;
}

/* Text sources are an immutable Udon string, model-owned UTF-16 code
 * units, or normalized code units in the workspace (`words`, one per int32).
 * The string reference stays a function argument; it is never stored in C
 * memory. */
static int32_t source_length(udon_string_t string, const uint16_t *units,
                             int32_t units_length, int32_t use_units) {
  return use_units ? units_length : udonStringLength(string);
}

static uint32_t source_unit(udon_string_t string, const uint16_t *units,
                            const int32_t *words, int32_t use_units,
                            int32_t index) {
  if (words)
    return (uint32_t)words[index];
  return use_units ? (uint32_t)units[index]
                   : (uint32_t)udonStringCodeUnitAt(string, index);
}

/* Which added tokens a text matches: all of them, only raw ones (in text
 * that is normalized afterwards) or only normalized ones (in normalized
 * text). */
#define UDONTOKENIZERS_ADDED_ALL (-1)
#define UDONTOKENIZERS_ADDED_RAW 0
#define UDONTOKENIZERS_ADDED_NORMALIZED 1

/* Returns the index of the longest added token of `kind` starting at
 * `position`, whose code unit is `first`, or -1. */
static int32_t match_added_token(const udontokenizers_model_t *model,
                                 udon_string_t string, const uint16_t *units,
                                 const int32_t *words, int32_t use_units,
                                 int32_t length, int32_t position,
                                 uint32_t first, int32_t kind) {
  const int32_t *offsets = model->added_token_offsets;
  const uint16_t *code_units = model->added_token_code_units;
  const int32_t *normalized = model->added_token_normalized;
  int32_t token_count = model->added_token_count;
  int32_t available = length - position;
  int32_t token;
  for (token = 0; token < token_count; ++token) {
    int32_t begin = offsets[token];
    int32_t token_length = offsets[token + 1] - begin;
    int32_t index;
    if (token_length <= 0 || token_length > available ||
        (uint32_t)code_units[begin] != first)
      continue;
    if (kind != UDONTOKENIZERS_ADDED_ALL &&
        (normalized && normalized[token] ? UDONTOKENIZERS_ADDED_NORMALIZED
                                         : UDONTOKENIZERS_ADDED_RAW) != kind)
      continue;
    for (index = 1; index < token_length; ++index)
      if (source_unit(string, units, words, use_units, position + index) !=
          (uint32_t)code_units[begin + index])
        break;
    if (index == token_length)
      return token;
  }
  return -1;
}

/* Class of a code point: the value of the last range starting at or before
 * it. The first range starts at 0. */
static int32_t split_class(const udontokenizers_model_t *model,
                           uint32_t scalar) {
  const int32_t *starts = model->split_class_starts;
  int32_t wanted = (int32_t)scalar;
  int32_t begin = 0;
  int32_t end = model->split_class_count;
  while (end - begin > 1) {
    int32_t middle = begin + ((end - begin) >> 1);
    if (starts[middle] <= wanted)
      begin = middle;
    else
      end = middle;
  }
  return model->split_class_values[begin];
}

static int32_t split_fold(const udontokenizers_model_t *model,
                          uint32_t scalar) {
  const int32_t *scalars = model->split_fold_scalars;
  int32_t wanted = (int32_t)scalar;
  int32_t begin = 0;
  int32_t end = model->split_fold_count;
  while (begin != end) {
    int32_t middle = begin + ((end - begin) >> 1);
    if (scalars[middle] < wanted)
      begin = middle + 1;
    else
      end = middle;
  }
  if (begin < model->split_fold_count && scalars[begin] == wanted)
    return model->split_fold_masks[begin];
  return 0;
}

/* Where piece starts go: flags on encoder symbols, or a list of offsets. */
typedef struct split_sink {
  int32_t *words;
  int32_t list;
  int32_t count;
  int32_t capacity;
} split_sink_t;

/* Records that a piece starts at `index`, a symbol index or a text offset.
 * Starts arrive in increasing order. */
static void split_mark(split_sink_t *sink, int32_t index) {
  if (!sink->list) {
    sink->words[index] |= UDONTOKENIZERS_PIECE_START;
    return;
  }
  if (sink->count < sink->capacity)
    sink->words[sink->count] = index;
  ++sink->count;
}

static void split_reset(udontokenizers_encoder_t *state) {
  state->split_state = UDONTOKENIZERS_SPLIT_START;
  state->split_value = 0;
  state->split_has_newline = 0;
  state->split_run_length = 0;
  state->split_run_start = 0;
  state->split_last = 0;
  state->split_last_is_space = 0;
}

/* Whether the pre-tokenizer drops the character: \s between words. */
static int32_t split_removes(const udontokenizers_model_t *model,
                             uint32_t scalar) {
  int32_t kind;
  if (model->pre_tokenizer != UDONTOKENIZERS_PRE_TOKENIZER_BYTE_LEVEL_WORDS)
    return 0;
  kind = split_class(model, scalar);
  return kind == UDONTOKENIZERS_SPLIT_CLASS_SPACE ||
         kind == UDONTOKENIZERS_SPLIT_CLASS_NEWLINE;
}

/* Feeds one character of a segment, found at `index`, to the scanner of the
 * word pieces
 *   's|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+
 * whose gaps, runs of \s, are dropped. The contractions are case-sensitive.
 * After 'r, 'v or 'l the piece start is decided one character late: without
 * the wanted second letter the apostrophe is a piece of its own and the
 * letter, at split_last, starts a letter run. */
static void split_feed_words(const udontokenizers_model_t *model,
                             udontokenizers_encoder_t *state,
                             split_sink_t *sink, uint32_t scalar,
                             int32_t index) {
  int32_t kind = split_class(model, scalar);
  for (;;) {
    int32_t current = state->split_state;
    if (current == UDONTOKENIZERS_SPLIT_START) {
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_SPACE ||
          kind == UDONTOKENIZERS_SPLIT_CLASS_NEWLINE)
        return;
      split_mark(sink, index);
      if (scalar == 0x27)
        state->split_state = UDONTOKENIZERS_SPLIT_APOSTROPHE;
      else if (kind == UDONTOKENIZERS_SPLIT_CLASS_LETTER)
        state->split_state = UDONTOKENIZERS_SPLIT_LETTERS;
      else if (kind == UDONTOKENIZERS_SPLIT_CLASS_OTHER)
        state->split_state = UDONTOKENIZERS_SPLIT_OTHERS;
      return;
    }
    if (current == UDONTOKENIZERS_SPLIT_APOSTROPHE) {
      if (scalar == 0x73 || scalar == 0x74 || scalar == 0x6d ||
          scalar == 0x64) {
        state->split_state = UDONTOKENIZERS_SPLIT_START;
        return;
      }
      if (scalar == 0x72 || scalar == 0x76 || scalar == 0x6c) {
        state->split_state = UDONTOKENIZERS_SPLIT_CONTRACTION;
        state->split_value = scalar == 0x6c ? 0x6c : 0x65;
        state->split_last = index;
        return;
      }
      state->split_state = UDONTOKENIZERS_SPLIT_OTHERS;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_CONTRACTION) {
      if ((int32_t)scalar == state->split_value) {
        state->split_state = UDONTOKENIZERS_SPLIT_START;
        return;
      }
      split_mark(sink, state->split_last);
      state->split_state = UDONTOKENIZERS_SPLIT_LETTERS;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_LETTERS) {
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_LETTER)
        return;
      state->split_state = UDONTOKENIZERS_SPLIT_START;
      continue;
    }
    /* UDONTOKENIZERS_SPLIT_OTHERS */
    if (kind == UDONTOKENIZERS_SPLIT_CLASS_OTHER)
      return;
    state->split_state = UDONTOKENIZERS_SPLIT_START;
  }
}

/* Feeds one character of a segment, found at `index`, to the scanner of
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
 *    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 * Every character starts a match, so the matches tile the segment. A piece
 * start is decided at most two characters late, except inside a run of
 * spaces and newlines, which is split only once the run ends:
 * - after its last newline, if it has one (\s*[\r\n]+);
 * - before its last space when a character follows (\s+(?!\S)); that space
 *   then prefixes a following letter run, or a following run of others if it
 *   is U+0020, or stands alone (\s+). */
static void split_feed(const udontokenizers_model_t *model,
                       udontokenizers_encoder_t *state, split_sink_t *sink,
                       uint32_t scalar, int32_t index) {
  int32_t kind;
  if (model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_BYTE_LEVEL_WORDS) {
    split_feed_words(model, state, sink, scalar, index);
    return;
  }
  kind = split_class(model, scalar);
  for (;;) {
    int32_t current = state->split_state;
    if (current == UDONTOKENIZERS_SPLIT_START) {
      split_mark(sink, index);
      if (scalar == 0x27) {
        state->split_state = UDONTOKENIZERS_SPLIT_APOSTROPHE;
      } else if (kind == UDONTOKENIZERS_SPLIT_CLASS_LETTER) {
        state->split_state = UDONTOKENIZERS_SPLIT_LETTERS;
      } else if (kind == UDONTOKENIZERS_SPLIT_CLASS_NUMBER) {
        state->split_state = UDONTOKENIZERS_SPLIT_NUMBERS;
        state->split_value = 1;
      } else if (kind == UDONTOKENIZERS_SPLIT_CLASS_OTHER) {
        state->split_state = UDONTOKENIZERS_SPLIT_OTHER;
      } else {
        state->split_state = UDONTOKENIZERS_SPLIT_SPACES;
        state->split_has_newline = kind == UDONTOKENIZERS_SPLIT_CLASS_NEWLINE;
        state->split_run_length = state->split_has_newline ? 0 : 1;
        state->split_run_start = index;
        state->split_last = index;
        state->split_last_is_space = scalar == 0x20;
      }
      return;
    }
    if (current == UDONTOKENIZERS_SPLIT_APOSTROPHE) {
      int32_t fold = split_fold(model, scalar);
      if (fold & UDONTOKENIZERS_SPLIT_FOLD_COMPLETES) {
        state->split_state = UDONTOKENIZERS_SPLIT_START;
        return;
      }
      if (fold & (UDONTOKENIZERS_SPLIT_FOLD_EXPECTS_E |
                  UDONTOKENIZERS_SPLIT_FOLD_EXPECTS_L)) {
        state->split_state = UDONTOKENIZERS_SPLIT_CONTRACTION;
        state->split_value = (fold & UDONTOKENIZERS_SPLIT_FOLD_EXPECTS_E)
                                 ? UDONTOKENIZERS_SPLIT_FOLD_E
                                 : UDONTOKENIZERS_SPLIT_FOLD_L;
        return;
      }
      /* No contraction: the apostrophe is an other character. */
      state->split_state = UDONTOKENIZERS_SPLIT_OTHER;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_CONTRACTION) {
      if (split_fold(model, scalar) & state->split_value) {
        state->split_state = UDONTOKENIZERS_SPLIT_START;
        return;
      }
      /* The apostrophe prefixes the letter run it started. */
      state->split_state = UDONTOKENIZERS_SPLIT_LETTERS;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_OTHER) {
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_LETTER) {
        state->split_state = UDONTOKENIZERS_SPLIT_LETTERS;
        return;
      }
      state->split_state = UDONTOKENIZERS_SPLIT_OTHERS;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_OTHERS) {
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_OTHER)
        return;
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_NEWLINE) {
        state->split_state = UDONTOKENIZERS_SPLIT_NEWLINES;
        return;
      }
      state->split_state = UDONTOKENIZERS_SPLIT_START;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_NEWLINES) {
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_NEWLINE)
        return;
      state->split_state = UDONTOKENIZERS_SPLIT_START;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_LETTERS) {
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_LETTER)
        return;
      state->split_state = UDONTOKENIZERS_SPLIT_START;
      continue;
    }
    if (current == UDONTOKENIZERS_SPLIT_NUMBERS) {
      if (kind == UDONTOKENIZERS_SPLIT_CLASS_NUMBER && state->split_value < 3) {
        ++state->split_value;
        return;
      }
      state->split_state = UDONTOKENIZERS_SPLIT_START;
      continue;
    }
    /* UDONTOKENIZERS_SPLIT_SPACES. The run length counts the spaces after
     * the last newline, which start at split_run_start. */
    if (kind == UDONTOKENIZERS_SPLIT_CLASS_NEWLINE) {
      state->split_has_newline = 1;
      state->split_run_length = 0;
      return;
    }
    if (kind == UDONTOKENIZERS_SPLIT_CLASS_SPACE) {
      if (!state->split_run_length)
        state->split_run_start = index;
      ++state->split_run_length;
      state->split_last = index;
      state->split_last_is_space = scalar == 0x20;
      return;
    }
    if (state->split_has_newline && state->split_run_length)
      split_mark(sink, state->split_run_start);
    if (!state->split_run_length) {
      state->split_state = UDONTOKENIZERS_SPLIT_START;
      continue;
    }
    if (state->split_run_length > 1)
      split_mark(sink, state->split_last);
    if (kind == UDONTOKENIZERS_SPLIT_CLASS_LETTER) {
      state->split_state = UDONTOKENIZERS_SPLIT_LETTERS;
      return;
    }
    if (kind == UDONTOKENIZERS_SPLIT_CLASS_OTHER &&
        state->split_last_is_space) {
      state->split_state = UDONTOKENIZERS_SPLIT_OTHERS;
      return;
    }
    state->split_state = UDONTOKENIZERS_SPLIT_START;
  }
}

/* Ends a segment: the rest of a space run after its last newline is a
 * piece of its own. Pending contractions end as they are, except that a
 * word piece 'r, 'v or 'l is two pieces. */
static void split_end(const udontokenizers_model_t *model,
                      udontokenizers_encoder_t *state, split_sink_t *sink) {
  if (model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_BYTE_LEVEL_WORDS) {
    if (state->split_state == UDONTOKENIZERS_SPLIT_CONTRACTION)
      split_mark(sink, state->split_last);
  } else if (state->split_state == UDONTOKENIZERS_SPLIT_SPACES &&
             state->split_has_newline && state->split_run_length)
    split_mark(sink, state->split_run_start);
  split_reset(state);
}

static void split_end_encoder(const udontokenizers_model_t *model,
                              udontokenizers_encoder_t *encoder,
                              int32_t *workspace) {
  split_sink_t sink;
  if (model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_NONE)
    return;
  sink.words = workspace;
  sink.list = 0;
  sink.count = 0;
  sink.capacity = 0;
  split_end(model, encoder, &sink);
}

static udontokenizersStatus_t fail(udontokenizers_encoder_t *encoder,
                                   udontokenizersStatus_t status) {
  encoder->status = status;
  return status;
}

/* Converts text to symbols from *position until the source ends or at least
 * `max_code_units` code units were consumed, matching added tokens of
 * `kind`. */
static udontokenizersStatus_t
encoder_scan(const udontokenizers_model_t *model,
             udontokenizers_encoder_t *encoder, udon_string_t string,
             const uint16_t *units, const int32_t *words, int32_t units_length,
             int32_t use_units, int32_t *workspace, int32_t *position_io,
             int32_t max_code_units, int32_t kind) {
  int32_t length;
  int32_t position;
  int32_t stop;
  int32_t prepend;
  int32_t replace_from;
  int32_t byte_level;
  split_sink_t sink;
  udontokenizersStatus_t status;
  length = source_length(string, units, units_length, use_units);
  position = *position_io;
  if (position < 0 || position > length)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  stop = length;
  if (max_code_units < length - position)
    stop = position + max_code_units;
  prepend = model->normalizer_prepend_scalar;
  replace_from = model->normalizer_replace_from_scalar;
  byte_level = model->pre_tokenizer != UDONTOKENIZERS_PRE_TOKENIZER_NONE;
  sink.words = workspace;
  sink.list = 0;
  sink.count = 0;
  sink.capacity = 0;
  for (; position < stop; ++position) {
    uint32_t scalar = source_unit(string, units, words, use_units, position);
    int32_t added = match_added_token(model, string, units, words, use_units,
                                      length, position, scalar, kind);
    if (added >= 0) {
      if (byte_level)
        split_end(model, encoder, &sink);
      status =
          append_symbol(encoder, workspace, -1 - model->added_token_ids[added]);
      if (status != UDONTOKENIZERS_STATUS_SUCCESS)
        return fail(encoder, status);
      encoder->segment_started = 0;
      position += model->added_token_offsets[added + 1] -
                  model->added_token_offsets[added] - 1;
      continue;
    }
    if (scalar >= 0xd800 && scalar <= 0xdbff) {
      uint32_t low;
      if (position + 1 >= length)
        return fail(encoder, UDONTOKENIZERS_STATUS_INVALID_UTF16);
      low = source_unit(string, units, words, use_units, ++position);
      if (low < 0xdc00 || low > 0xdfff)
        return fail(encoder, UDONTOKENIZERS_STATUS_INVALID_UTF16);
      scalar = 0x10000 + ((scalar - 0xd800) << 10) + (low - 0xdc00);
    } else if (scalar >= 0xdc00 && scalar <= 0xdfff) {
      return fail(encoder, UDONTOKENIZERS_STATUS_INVALID_UTF16);
    }
    if (byte_level) {
      /* ByteLevel: the character's UTF-8 bytes, then the scanner, which may
       * mark this character's first symbol or an earlier one. */
      int32_t first = encoder->count;
      if (!split_removes(model, scalar)) {
        status = append_fallback(model, encoder, workspace, scalar);
        if (status != UDONTOKENIZERS_STATUS_SUCCESS)
          return fail(encoder, status);
      }
      split_feed(model, encoder, &sink, scalar, first);
      continue;
    }
    if (!encoder->segment_started) {
      encoder->segment_started = 1;
      if (prepend >= 0) {
        status = append_scalar(model, encoder, workspace, (uint32_t)prepend);
        if (status != UDONTOKENIZERS_STATUS_SUCCESS)
          return fail(encoder, status);
      }
    }
    if (replace_from >= 0 && scalar == (uint32_t)replace_from)
      scalar = (uint32_t)model->normalizer_replace_to_scalar;
    status = append_scalar(model, encoder, workspace, scalar);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return fail(encoder, status);
  }
  *position_io = position;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

/* A model with a normalizer appends text first and normalizes it in Step,
 * because NFC and normalized added tokens look ahead. For an encoder of
 * capacity n the workspace then holds, until merging reuses it:
 *   [n, 2n)  the composed code points of the text between raw added tokens
 *   [2n, 4n) the waiting non-starters, then the normalized UTF-16 code units
 *   [4n, 6n) the appended text: code points, and -1 - ID for each raw added
 *            token */
#define UDONTOKENIZERS_NORMALIZE_COMPOSE 0
#define UDONTOKENIZERS_NORMALIZE_EMIT 1
#define UDONTOKENIZERS_NORMALIZE_SCAN 2

static udontokenizersStatus_t
encoder_append(const udontokenizers_model_t *model,
               udontokenizers_encoder_t *encoder, udon_string_t string,
               const uint16_t *units, int32_t units_length, int32_t use_units,
               int32_t *workspace, int32_t *position_io,
               int32_t max_code_units) {
  int32_t length;
  int32_t position;
  int32_t stop;
  int32_t *text;
  int32_t text_capacity;
  if (!model || !encoder || !workspace || !position_io || max_code_units <= 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  if (encoder->status != UDONTOKENIZERS_STATUS_SUCCESS)
    return (udontokenizersStatus_t)encoder->status;
#if !(defined(__clang__) && defined(__SPIR__))
  if (use_units ? (!units && units_length) : !string)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
#endif
  if (encoder->phase != UDONTOKENIZERS_PHASE_TEXT ||
      (use_units && units_length < 0))
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  if (!model->normalizer_flags)
    return encoder_scan(model, encoder, string, units, 0, units_length,
                        use_units, workspace, position_io, max_code_units,
                        UDONTOKENIZERS_ADDED_ALL);
  length = source_length(string, units, units_length, use_units);
  position = *position_io;
  if (position < 0 || position > length)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  stop = length;
  if (max_code_units < length - position)
    stop = position + max_code_units;
  text = workspace + 4 * encoder->capacity;
  text_capacity = 2 * encoder->capacity;
  for (; position < stop; ++position) {
    uint32_t scalar = source_unit(string, units, 0, use_units, position);
    int32_t added =
        match_added_token(model, string, units, 0, use_units, length, position,
                          scalar, UDONTOKENIZERS_ADDED_RAW);
    int32_t item;
    if (added >= 0) {
      item = -1 - model->added_token_ids[added];
      position += model->added_token_offsets[added + 1] -
                  model->added_token_offsets[added] - 1;
    } else {
      if (scalar >= 0xd800 && scalar <= 0xdbff) {
        uint32_t low;
        if (position + 1 >= length)
          return fail(encoder, UDONTOKENIZERS_STATUS_INVALID_UTF16);
        low = source_unit(string, units, 0, use_units, ++position);
        if (low < 0xdc00 || low > 0xdfff)
          return fail(encoder, UDONTOKENIZERS_STATUS_INVALID_UTF16);
        scalar = 0x10000 + ((scalar - 0xd800) << 10) + (low - 0xdc00);
      } else if (scalar >= 0xdc00 && scalar <= 0xdfff) {
        return fail(encoder, UDONTOKENIZERS_STATUS_INVALID_UTF16);
      }
      item = (int32_t)scalar;
    }
    if (encoder->text_count >= text_capacity)
      return fail(encoder, UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL);
    text[encoder->text_count++] = item;
  }
  *position_io = position;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

/* Normalizes the appended text, one unit of work per appended character,
 * composed code point or normalized character: each text between raw added
 * tokens is composed, then replaced and lowercased into UTF-16, then
 * converted to symbols with the normalized added tokens; each raw added
 * token then becomes its symbol. *done is set once the whole text is
 * symbols. */
static udontokenizersStatus_t
encoder_normalize(const udontokenizers_model_t *model,
                  udontokenizers_encoder_t *encoder, int32_t *workspace,
                  int32_t max_work, int32_t *work, int32_t *done) {
  int32_t capacity = encoder->capacity;
  int32_t *composed = workspace + capacity;
  int32_t *normalized = workspace + 2 * capacity;
  int32_t *text = workspace + 4 * capacity;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  *done = 0;
  while (*work < max_work) {
    int32_t stage = encoder->normalize_stage;
    int32_t position = encoder->normalize_position;
    int32_t cursor = encoder->normalize_cursor;
    ++*work;
    if (stage == UDONTOKENIZERS_NORMALIZE_COMPOSE) {
      if (cursor < encoder->text_count && text[cursor] >= 0) {
        status = normalizer_append(model, encoder, composed, capacity,
                                   normalized, 2 * capacity, text[cursor]);
        encoder->normalize_cursor = cursor + 1;
      } else {
        status =
            normalizer_finish(model, encoder, composed, capacity, normalized);
        encoder->normalize_stage = UDONTOKENIZERS_NORMALIZE_EMIT;
        encoder->normalize_position = 0;
        encoder->normalize_units = 0;
        encoder->normalized_space_run = 0;
      }
    } else if (stage == UDONTOKENIZERS_NORMALIZE_EMIT) {
      if (position < encoder->nfc_count) {
        status = normalizer_emit(model, encoder, composed[position], normalized,
                                 2 * capacity, &encoder->normalize_units);
        encoder->normalize_position = position + 1;
      } else {
        encoder->normalize_stage = UDONTOKENIZERS_NORMALIZE_SCAN;
        encoder->normalize_position = 0;
      }
    } else if (position < encoder->normalize_units) {
      status = encoder_scan(model, encoder, (udon_string_t)0, 0, normalized,
                            encoder->normalize_units, 1, workspace, &position,
                            1, UDONTOKENIZERS_ADDED_NORMALIZED);
      encoder->normalize_position = position;
    } else if (cursor >= encoder->text_count) {
      *done = 1;
      return UDONTOKENIZERS_STATUS_SUCCESS;
    } else {
      /* A raw added token ends the text before it. */
      split_end_encoder(model, encoder, workspace);
      status = append_symbol(encoder, workspace, text[cursor]);
      encoder->segment_started = 0;
      encoder->normalize_cursor = cursor + 1;
      encoder->normalize_stage = UDONTOKENIZERS_NORMALIZE_COMPOSE;
      normalizer_reset(encoder);
    }
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return fail(encoder, status);
  }
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static udontokenizersStatus_t heap_push(udontokenizers_encoder_t *encoder,
                                        int32_t *heap, int32_t rank,
                                        int32_t position) {
  int32_t bits = encoder->position_bits;
  int32_t index = encoder->heap_count;
  int32_t key;
  if (rank < 0 || (rank >> (31 - bits)) != 0 || index >= 2 * encoder->capacity)
    return UDONTOKENIZERS_STATUS_INVALID_MODEL;
  key = (rank << bits) | position;
  encoder->heap_count = index + 1;
  while (index != 0) {
    int32_t parent = (index - 1) >> 1;
    int32_t parent_key = heap[parent];
    if (parent_key <= key)
      break;
    heap[index] = parent_key;
    index = parent;
  }
  heap[index] = key;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static int32_t heap_pop(udontokenizers_encoder_t *encoder, int32_t *heap) {
  int32_t top = heap[0];
  int32_t count = encoder->heap_count - 1;
  int32_t last = heap[count];
  int32_t index = 0;
  encoder->heap_count = count;
  for (;;) {
    int32_t child = 2 * index + 1;
    int32_t child_key;
    if (child >= count)
      break;
    child_key = heap[child];
    if (child + 1 < count) {
      int32_t other_key = heap[child + 1];
      if (other_key < child_key) {
        child_key = other_key;
        ++child;
      }
    }
    if (child_key >= last)
      break;
    heap[index] = child_key;
    index = child;
  }
  if (count > 0)
    heap[index] = last;
  return top;
}

static udontokenizersStatus_t encoder_step(const udontokenizers_model_t *model,
                                           udontokenizers_encoder_t *encoder,
                                           int32_t *workspace, int32_t max_work,
                                           int32_t *finished) {
  const int32_t *lefts;
  const int32_t *rights;
  const int32_t *slots;
  const int32_t *results;
  const int32_t *ranks;
  int32_t *previous;
  int32_t *next;
  int32_t *candidates;
  int32_t *heap;
  int32_t merge_count;
  int32_t mask;
  int32_t multiplier;
  int32_t capacity;
  int32_t count;
  int32_t work = 0;
  udontokenizersStatus_t status;
  if (!model || !encoder || !workspace || !finished || max_work <= 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  *finished = 0;
  if (encoder->status != UDONTOKENIZERS_STATUS_SUCCESS)
    return (udontokenizersStatus_t)encoder->status;
  if (encoder->phase == UDONTOKENIZERS_PHASE_FINISHED) {
    *finished = 1;
    return UDONTOKENIZERS_STATUS_SUCCESS;
  }
  lefts = model->merge_left_token_ids;
  rights = model->merge_right_token_ids;
  slots = model->merge_hash_slots;
  results = model->merge_result_token_ids;
  ranks = model->merge_ranks;
  merge_count = model->merge_count;
  mask = model->merge_hash_mask;
  multiplier = model->merge_hash_multiplier;
  capacity = encoder->capacity;
  count = encoder->count;
  previous = workspace + capacity;
  next = previous + capacity;
  candidates = next + capacity;
  heap = candidates + capacity;
  if (encoder->phase == UDONTOKENIZERS_PHASE_TEXT)
    encoder->phase = model->normalizer_flags ? UDONTOKENIZERS_PHASE_NORMALIZE
                                             : UDONTOKENIZERS_PHASE_END_TEXT;
  if (encoder->phase == UDONTOKENIZERS_PHASE_NORMALIZE) {
    int32_t done = 0;
    status =
        encoder_normalize(model, encoder, workspace, max_work, &work, &done);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS || !done)
      return status;
    encoder->phase = UDONTOKENIZERS_PHASE_END_TEXT;
  }
  if (encoder->phase == UDONTOKENIZERS_PHASE_END_TEXT) {
    int32_t index;
    split_end_encoder(model, encoder, workspace);
    for (index = 0; encoder->add_special_tokens &&
                    index < model->special_suffix_token_count;
         ++index) {
      status = append_symbol(encoder, workspace,
                             -1 - model->special_suffix_token_ids[index]);
      if (status != UDONTOKENIZERS_STATUS_SUCCESS)
        return fail(encoder, status);
    }
    encoder->phase = model->end_of_word_byte_token_ids
                         ? UDONTOKENIZERS_PHASE_SUFFIX
                         : UDONTOKENIZERS_PHASE_LINK;
    encoder->cursor = 0;
    encoder->heap_count = 0;
    count = encoder->count;
  }
  if (encoder->phase == UDONTOKENIZERS_PHASE_SUFFIX) {
    int32_t cursor = encoder->cursor;
    for (; cursor < count; ++cursor) {
      int32_t symbol = workspace[cursor];
      if (work >= max_work) {
        encoder->cursor = cursor;
        return UDONTOKENIZERS_STATUS_SUCCESS;
      }
      ++work;
      /* A byte symbol ends a piece before a piece start, an added token or
       * the end. */
      if (symbol >= 0) {
        int32_t next = cursor + 1 < count ? workspace[cursor + 1] : -1;
        int32_t value = symbol & UDONTOKENIZERS_TOKEN_MASK;
        workspace[cursor] = (symbol & UDONTOKENIZERS_PIECE_START) |
                            (next < 0 || (next & UDONTOKENIZERS_PIECE_START)
                                 ? model->end_of_word_byte_token_ids[value]
                                 : model->byte_token_ids[value]);
      }
    }
    encoder->phase = UDONTOKENIZERS_PHASE_LINK;
    encoder->cursor = 0;
  }
  if (encoder->phase == UDONTOKENIZERS_PHASE_LINK) {
    int32_t cursor = encoder->cursor;
    for (; cursor < count; ++cursor) {
      int32_t candidate = -1;
      if (work >= max_work) {
        encoder->cursor = cursor;
        return UDONTOKENIZERS_STATUS_SUCCESS;
      }
      ++work;
      previous[cursor] = cursor - 1;
      if (cursor + 1 < count) {
        int32_t left = workspace[cursor];
        int32_t right = workspace[cursor + 1];
        next[cursor] = cursor + 1;
        /* A piece start never merges with the symbol before it. */
        if (left >= 0 && right >= 0 && right < UDONTOKENIZERS_PIECE_START)
          candidate =
              find_merge(lefts, rights, merge_count, slots, mask, multiplier,
                         left & UDONTOKENIZERS_TOKEN_MASK, right);
      } else {
        next[cursor] = -1;
      }
      candidates[cursor] = candidate;
      if (candidate >= 0) {
        status = heap_push(encoder, heap, ranks[candidate], cursor);
        if (status != UDONTOKENIZERS_STATUS_SUCCESS)
          return fail(encoder, status);
      }
    }
    encoder->phase = UDONTOKENIZERS_PHASE_MERGE;
  }
  if (encoder->phase == UDONTOKENIZERS_PHASE_MERGE) {
    int32_t bits = encoder->position_bits;
    int32_t position_mask = encoder->position_mask;
    while (encoder->heap_count > 0) {
      int32_t key;
      int32_t position;
      int32_t candidate;
      int32_t right;
      int32_t after;
      int32_t before;
      int32_t merged;
      if (work >= max_work)
        return UDONTOKENIZERS_STATUS_SUCCESS;
      ++work;
      key = heap_pop(encoder, heap);
      position = key & position_mask;
      candidate = candidates[position];
      if (candidate < 0 || ranks[candidate] != (key >> bits))
        continue;
      merged = results[candidate];
      right = next[position];
      after = next[right];
      workspace[position] =
          merged | (workspace[position] & UDONTOKENIZERS_PIECE_START);
      candidates[right] = -1;
      next[position] = after;
      candidate = -1;
      if (after >= 0) {
        int32_t following = workspace[after];
        previous[after] = position;
        if (following >= 0 && following < UDONTOKENIZERS_PIECE_START)
          candidate = find_merge(lefts, rights, merge_count, slots, mask,
                                 multiplier, merged, following);
      }
      candidates[position] = candidate;
      if (candidate >= 0) {
        status = heap_push(encoder, heap, ranks[candidate], position);
        if (status != UDONTOKENIZERS_STATUS_SUCCESS)
          return fail(encoder, status);
      }
      before = previous[position];
      if (before >= 0 && workspace[position] < UDONTOKENIZERS_PIECE_START) {
        int32_t preceding = workspace[before];
        if (preceding >= 0) {
          candidate =
              find_merge(lefts, rights, merge_count, slots, mask, multiplier,
                         preceding & UDONTOKENIZERS_TOKEN_MASK, merged);
          candidates[before] = candidate;
          if (candidate >= 0) {
            status = heap_push(encoder, heap, ranks[candidate], before);
            if (status != UDONTOKENIZERS_STATUS_SUCCESS)
              return fail(encoder, status);
          }
        }
      }
    }
    encoder->phase = UDONTOKENIZERS_PHASE_EMIT;
    encoder->cursor = 0;
    /* The emptied heap count becomes the number of emitted tokens. */
    encoder->heap_count = 0;
  }
  {
    /* Compact the live symbols to the front. A token is never written past
     * the symbol it came from, so the walk reads only unwritten symbols. */
    int32_t cursor = encoder->cursor;
    int32_t emitted = encoder->heap_count;
    while (cursor >= 0 && cursor < count) {
      int32_t symbol;
      if (work >= max_work) {
        encoder->cursor = cursor;
        encoder->heap_count = emitted;
        return UDONTOKENIZERS_STATUS_SUCCESS;
      }
      ++work;
      symbol = workspace[cursor];
      workspace[emitted++] =
          symbol < 0 ? -1 - symbol : symbol & UDONTOKENIZERS_TOKEN_MASK;
      cursor = next[cursor];
    }
    encoder->cursor = 0;
    encoder->heap_count = 0;
    encoder->count = emitted;
  }
  encoder->phase = UDONTOKENIZERS_PHASE_FINISHED;
  *finished = 1;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

udontokenizersStatus_t udontokenizersEncoderBeginRaw(
    const udontokenizers_model_t *model, udontokenizers_encoder_t *encoder,
    int32_t *workspace, int32_t workspace_words, int32_t add_special_tokens) {
  int32_t position_bits = 31;
  int32_t position_mask = 0x7fffffff;
  int32_t ranks;
  int32_t capacity;
  if (!model || !encoder || !workspace || workspace_words < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  encoder->count = 0;
  encoder->capacity = 0;
  encoder->segment_started = 0;
  encoder->phase = UDONTOKENIZERS_PHASE_TEXT;
  encoder->cursor = 0;
  encoder->heap_count = 0;
  encoder->position_bits = 31;
  encoder->position_mask = 0x7fffffff;
  encoder->status = UDONTOKENIZERS_STATUS_SUCCESS;
  encoder->add_special_tokens = add_special_tokens != 0;
  encoder->text_count = 0;
  encoder->normalize_stage = UDONTOKENIZERS_NORMALIZE_COMPOSE;
  encoder->normalize_cursor = 0;
  encoder->normalize_position = 0;
  encoder->normalize_units = 0;
  split_reset(encoder);
  normalizer_reset(encoder);
  if (!valid_model(model))
    return fail(encoder, UDONTOKENIZERS_STATUS_INVALID_MODEL);
  /* Ranks are below merge_count. Every bit they need is taken from the
   * position field of a non-negative heap key. */
  for (ranks = model->merge_count; ranks > 0; ranks >>= 1) {
    --position_bits;
    position_mask >>= 1;
  }
  capacity = workspace_words / 6;
  if (capacity > position_mask)
    capacity = position_mask;
  encoder->capacity = capacity;
  encoder->position_bits = position_bits;
  encoder->position_mask = position_mask;
  if (add_special_tokens && model->bos_token_id >= 0) {
    udontokenizersStatus_t status =
        append_symbol(encoder, workspace, -1 - model->bos_token_id);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return fail(encoder, status);
  }
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

udontokenizersStatus_t
udontokenizersEncoderAppendRaw(const udontokenizers_model_t *model,
                               udontokenizers_encoder_t *encoder,
                               udon_string_t text, int32_t *workspace) {
  int32_t position = 0;
  return encoder_append(model, encoder, text, 0, 0, 0, workspace, &position,
                        UDONTOKENIZERS_UNBOUNDED);
}

udontokenizersStatus_t udontokenizersEncoderAppendPartRaw(
    const udontokenizers_model_t *model, udontokenizers_encoder_t *encoder,
    udon_string_t text, int32_t *position, int32_t max_code_units,
    int32_t *finished, int32_t *workspace) {
  udontokenizersStatus_t status;
  if (!finished)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  *finished = 0;
  status = encoder_append(model, encoder, text, 0, 0, 0, workspace, position,
                          max_code_units);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    *finished = *position >= udonStringLength(text);
  return status;
}

udontokenizersStatus_t udontokenizersEncoderAppendCodeUnitsRaw(
    const udontokenizers_model_t *model, udontokenizers_encoder_t *encoder,
    const uint16_t *code_units, int32_t length, int32_t *workspace) {
  int32_t position = 0;
  return encoder_append(model, encoder, (udon_string_t)0, code_units, length, 1,
                        workspace, &position, UDONTOKENIZERS_UNBOUNDED);
}

udontokenizersStatus_t udontokenizersEncoderStepRaw(
    const udontokenizers_model_t *model, udontokenizers_encoder_t *encoder,
    int32_t *workspace, int32_t max_work, int32_t *finished) {
  return encoder_step(model, encoder, workspace, max_work, finished);
}

udontokenizersStatus_t
udontokenizersEncoderFinishRaw(const udontokenizers_model_t *model,
                               udontokenizers_encoder_t *encoder,
                               int32_t *workspace, int32_t *output_count) {
  int32_t finished = 0;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (!output_count)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  while (status == UDONTOKENIZERS_STATUS_SUCCESS && !finished)
    status = encoder_step(model, encoder, workspace, UDONTOKENIZERS_UNBOUNDED,
                          &finished);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    *output_count = encoder->count;
  return status;
}

udontokenizersStatus_t udontokenizersEncoderFinishPaddedRaw(
    const udontokenizers_model_t *model, udontokenizers_encoder_t *encoder,
    int32_t *workspace, int32_t max_length, int32_t pad_token_id,
    int32_t *output_count) {
  int32_t count = 0;
  int32_t prefix;
  int32_t suffix;
  int32_t keep;
  int32_t index;
  udontokenizersStatus_t status;
  if (!model || !encoder || !workspace || !output_count || max_length < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  status = udontokenizersEncoderFinishRaw(model, encoder, workspace, &count);
  if (status != UDONTOKENIZERS_STATUS_SUCCESS)
    return status;
  prefix = encoder->add_special_tokens && model->bos_token_id >= 0;
  suffix = encoder->add_special_tokens ? model->special_suffix_token_count : 0;
  if (max_length < prefix + suffix)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  if (max_length > encoder->capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  keep = count - prefix - suffix;
  if (keep > max_length - prefix - suffix) {
    keep = max_length - prefix - suffix;
    /* The trailing special tokens follow the kept text. */
    for (index = 0; index < suffix; ++index)
      workspace[prefix + keep + index] = workspace[count - suffix + index];
    count = max_length;
  }
  for (index = count; index < max_length; ++index)
    workspace[index] = pad_token_id;
  encoder->count = max_length;
  *output_count = max_length;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static udontokenizersStatus_t
encode(const udontokenizers_model_t *model, udon_string_t input,
       udon_int32_array_t managed_output, int32_t *raw_output, int32_t use_raw,
       int32_t output_capacity, int32_t *output_count, int32_t *workspace,
       int32_t workspace_words) {
  udontokenizers_encoder_t encoder;
  udontokenizersStatus_t status;
  int32_t count = 0;
  int32_t index;
  if (!model || !output_count || output_capacity < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
#if !(defined(__clang__) && defined(__SPIR__))
  if (!input || (use_raw ? !raw_output : !managed_output))
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
#endif
  status = udontokenizersEncoderBeginRaw(model, &encoder, workspace,
                                         workspace_words, 1);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderAppendRaw(model, &encoder, input, workspace);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = udontokenizersEncoderFinishRaw(model, &encoder, workspace, &count);
  if (status != UDONTOKENIZERS_STATUS_SUCCESS)
    return status;
  if (count > output_capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  if (use_raw) {
    for (index = 0; index < count; ++index)
      raw_output[index] = workspace[index];
  } else {
    for (index = 0; index < count; ++index)
      udonInt32ArraySet(managed_output, index, workspace[index]);
  }
  *output_count = count;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

udontokenizersStatus_t
udontokenizersEncode(const udontokenizers_model_t *model, udon_string_t input,
                     udon_int32_array_t output, int32_t output_capacity,
                     int32_t *output_count, int32_t *workspace,
                     int32_t workspace_words) {
  if (output_capacity < 0 || output_capacity > udonInt32ArrayLength(output))
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  return encode(model, input, output, 0, 0, output_capacity, output_count,
                workspace, workspace_words);
}

udontokenizersStatus_t
udontokenizersEncodeRaw(const udontokenizers_model_t *model,
                        udon_string_t input, int32_t *output,
                        int32_t output_capacity, int32_t *output_count,
                        int32_t *workspace, int32_t workspace_words) {
  return encode(model, input, (udon_int32_array_t)0, output, 1, output_capacity,
                output_count, workspace, workspace_words);
}

/* The pieces of `input`: their starts, and their ends when `piece_ends` is
 * not null. A piece ends at the next start, at a removed character or at
 * the end of the text. */
static udontokenizersStatus_t
pre_tokenize(const udontokenizers_model_t *model, udon_string_t input,
             int32_t *piece_starts, int32_t *piece_ends, int32_t capacity,
             int32_t *piece_count) {
  udontokenizers_encoder_t state;
  split_sink_t sink;
  int32_t length;
  int32_t position;
  int32_t piece;
  if (!model || !piece_starts || !piece_count || capacity < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
#if !(defined(__clang__) && defined(__SPIR__))
  if (!input)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
#endif
  if (!valid_model(model))
    return UDONTOKENIZERS_STATUS_INVALID_MODEL;
  length = udonStringLength(input);
  sink.words = piece_starts;
  sink.list = 1;
  sink.count = 0;
  sink.capacity = capacity;
  if (model->pre_tokenizer == UDONTOKENIZERS_PRE_TOKENIZER_NONE) {
    if (length)
      split_mark(&sink, 0);
  } else {
    split_reset(&state);
    for (position = 0; position < length; ++position) {
      uint32_t scalar = (uint32_t)udonStringCodeUnitAt(input, position);
      int32_t start = position;
      if (scalar >= 0xd800 && scalar <= 0xdbff) {
        uint32_t low;
        if (position + 1 >= length)
          return UDONTOKENIZERS_STATUS_INVALID_UTF16;
        low = (uint32_t)udonStringCodeUnitAt(input, ++position);
        if (low < 0xdc00 || low > 0xdfff)
          return UDONTOKENIZERS_STATUS_INVALID_UTF16;
        scalar = 0x10000 + ((scalar - 0xd800) << 10) + (low - 0xdc00);
      } else if (scalar >= 0xdc00 && scalar <= 0xdfff) {
        return UDONTOKENIZERS_STATUS_INVALID_UTF16;
      }
      split_feed(model, &state, &sink, scalar, start);
    }
    split_end(model, &state, &sink);
  }
  if (sink.count > capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  if (piece_ends) {
    /* Removed characters are BMP code units (\s). */
    for (piece = 0; piece < sink.count; ++piece) {
      int32_t limit = piece + 1 < sink.count ? piece_starts[piece + 1] : length;
      for (position = piece_starts[piece];
           position < limit &&
           !split_removes(model,
                          (uint32_t)udonStringCodeUnitAt(input, position));
           ++position) {
      }
      piece_ends[piece] = position;
    }
  }
  *piece_count = sink.count;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

udontokenizersStatus_t
udontokenizersPreTokenizeRaw(const udontokenizers_model_t *model,
                             udon_string_t input, int32_t *piece_offsets,
                             int32_t capacity, int32_t *piece_count) {
  return pre_tokenize(model, input, piece_offsets, 0, capacity, piece_count);
}

udontokenizersStatus_t
udontokenizersPreTokenizeSpansRaw(const udontokenizers_model_t *model,
                                  udon_string_t input, int32_t *piece_starts,
                                  int32_t *piece_ends, int32_t capacity,
                                  int32_t *piece_count) {
  if (!piece_ends)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  return pre_tokenize(model, input, piece_starts, piece_ends, capacity,
                      piece_count);
}

udontokenizersStatus_t
udontokenizersNormalizeRaw(const udontokenizers_model_t *model,
                           udon_string_t input, int32_t *output,
                           int32_t capacity, int32_t *output_count,
                           int32_t *workspace, int32_t workspace_words) {
  udontokenizers_encoder_t state;
  int32_t *composed;
  int32_t *pending;
  int32_t half;
  int32_t length;
  int32_t position;
  int32_t count = 0;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (!model || !output || !output_count || capacity < 0 || !workspace ||
      workspace_words < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
#if !(defined(__clang__) && defined(__SPIR__))
  if (!input)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
#endif
  if (!valid_normalizer(model))
    return UDONTOKENIZERS_STATUS_INVALID_MODEL;
  half = workspace_words >> 1;
  composed = workspace;
  pending = workspace + half;
  normalizer_reset(&state);
  length = udonStringLength(input);
  for (position = 0;
       status == UDONTOKENIZERS_STATUS_SUCCESS && position < length;
       ++position) {
    uint32_t scalar = (uint32_t)udonStringCodeUnitAt(input, position);
    if (scalar >= 0xd800 && scalar <= 0xdbff) {
      uint32_t low;
      if (position + 1 >= length)
        return UDONTOKENIZERS_STATUS_INVALID_UTF16;
      low = (uint32_t)udonStringCodeUnitAt(input, ++position);
      if (low < 0xdc00 || low > 0xdfff)
        return UDONTOKENIZERS_STATUS_INVALID_UTF16;
      scalar = 0x10000 + ((scalar - 0xd800) << 10) + (low - 0xdc00);
    } else if (scalar >= 0xdc00 && scalar <= 0xdfff) {
      return UDONTOKENIZERS_STATUS_INVALID_UTF16;
    }
    status = normalizer_append(model, &state, composed, half, pending,
                               workspace_words - half, (int32_t)scalar);
  }
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = normalizer_finish(model, &state, composed, half, pending);
  for (position = 0;
       status == UDONTOKENIZERS_STATUS_SUCCESS && position < state.nfc_count;
       ++position)
    status = normalizer_emit(model, &state, composed[position], output,
                             capacity, &count);
  if (status != UDONTOKENIZERS_STATUS_SUCCESS)
    return status;
  *output_count = count;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static int32_t valid_chat_role(const udontokenizers_chat_template_t *chat,
                               int32_t role) {
  if (!chat || !chat->code_units || !chat->role_prefix_offsets ||
      !chat->role_prefix_lengths || !chat->role_suffix_offsets ||
      !chat->role_suffix_lengths || role < 0 ||
      role >= UDONTOKENIZERS_CHAT_ROLE_COUNT)
    return 0;
  return chat->role_prefix_lengths[role] >= 0 &&
         chat->role_suffix_lengths[role] >= 0;
}

udontokenizersStatus_t udontokenizersEncoderAppendChatMessagePartRaw(
    const udontokenizers_model_t *model,
    const udontokenizers_chat_template_t *chat,
    udontokenizers_encoder_t *encoder, int32_t role, udon_string_t content,
    int32_t *position, int32_t max_code_units, int32_t *finished,
    int32_t *workspace) {
  int32_t prefix_length;
  int32_t content_length;
  int32_t suffix_length;
  int32_t start;
  int32_t local;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (!position || !finished || max_code_units <= 0 ||
      !valid_chat_role(chat, role))
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  *finished = 0;
  prefix_length = chat->role_prefix_lengths[role];
  suffix_length = chat->role_suffix_lengths[role];
  content_length = udonStringLength(content);
  start = *position;
  if (start < 0 || start > prefix_length + content_length + suffix_length)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  if (*position < prefix_length) {
    local = *position;
    status = encoder_append(model, encoder, (udon_string_t)0,
                            chat->code_units + chat->role_prefix_offsets[role],
                            prefix_length, 1, workspace, &local,
                            max_code_units - (*position - start));
    *position = local;
  }
  if (status == UDONTOKENIZERS_STATUS_SUCCESS && *position >= prefix_length &&
      *position < prefix_length + content_length &&
      *position - start < max_code_units) {
    local = *position - prefix_length;
    status = encoder_append(model, encoder, content, 0, 0, 0, workspace, &local,
                            max_code_units - (*position - start));
    *position = prefix_length + local;
  }
  if (status == UDONTOKENIZERS_STATUS_SUCCESS &&
      *position >= prefix_length + content_length &&
      *position < prefix_length + content_length + suffix_length &&
      *position - start < max_code_units) {
    local = *position - prefix_length - content_length;
    status = encoder_append(model, encoder, (udon_string_t)0,
                            chat->code_units + chat->role_suffix_offsets[role],
                            suffix_length, 1, workspace, &local,
                            max_code_units - (*position - start));
    *position = prefix_length + content_length + local;
  }
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    *finished = *position >= prefix_length + content_length + suffix_length;
  return status;
}

udontokenizersStatus_t udontokenizersEncoderAppendChatMessageRaw(
    const udontokenizers_model_t *model,
    const udontokenizers_chat_template_t *chat,
    udontokenizers_encoder_t *encoder, int32_t role, udon_string_t content,
    int32_t *workspace) {
  int32_t position = 0;
  int32_t finished = 0;
  return udontokenizersEncoderAppendChatMessagePartRaw(
      model, chat, encoder, role, content, &position, UDONTOKENIZERS_UNBOUNDED,
      &finished, workspace);
}

/* Length of the end-of-sequence added token's text when `role`'s suffix
 * starts with it, else -1. */
static int32_t
chat_suffix_eos_length(const udontokenizers_model_t *model,
                       const udontokenizers_chat_template_t *chat,
                       int32_t role) {
  const int32_t *offsets = model->added_token_offsets;
  int32_t suffix_offset = chat->role_suffix_offsets[role];
  int32_t token;
  if (model->eos_token_id < 0)
    return -1;
  for (token = 0; token < model->added_token_count; ++token) {
    int32_t begin = offsets[token];
    int32_t length = offsets[token + 1] - begin;
    int32_t index;
    if (model->added_token_ids[token] != model->eos_token_id || length <= 0 ||
        length > chat->role_suffix_lengths[role])
      continue;
    for (index = 0; index < length; ++index)
      if (chat->code_units[suffix_offset + index] !=
          model->added_token_code_units[begin + index])
        break;
    if (index == length)
      return length;
  }
  return -1;
}

udontokenizersStatus_t udontokenizersEncoderAppendChatTurnPartRaw(
    const udontokenizers_model_t *model,
    const udontokenizers_chat_template_t *chat,
    udontokenizers_encoder_t *encoder, int32_t previous_role, int32_t role,
    udon_string_t content, int32_t *position, int32_t max_code_units,
    int32_t *finished, int32_t *workspace) {
  int32_t eos_length;
  int32_t rest_length;
  int32_t start;
  int32_t local;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (!model || !encoder || !position || !finished || max_code_units <= 0 ||
      !valid_chat_role(chat, previous_role) || !valid_chat_role(chat, role))
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  *finished = 0;
  eos_length = chat_suffix_eos_length(model, chat, previous_role);
  if (eos_length < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  rest_length = chat->role_suffix_lengths[previous_role] - eos_length;
  start = *position;
  if (start < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  /* The end-of-sequence added token already ended a segment. */
  if (!start && encoder->phase == UDONTOKENIZERS_PHASE_TEXT) {
    encoder->segment_started = 0;
    split_end_encoder(model, encoder, workspace);
  }
  if (start < rest_length) {
    local = start;
    status = encoder_append(model, encoder, (udon_string_t)0,
                            chat->code_units +
                                chat->role_suffix_offsets[previous_role] +
                                eos_length,
                            rest_length, 1, workspace, &local, max_code_units);
    *position = local;
  }
  if (status == UDONTOKENIZERS_STATUS_SUCCESS && *position >= rest_length &&
      *position - start < max_code_units) {
    local = *position - rest_length;
    status = udontokenizersEncoderAppendChatMessagePartRaw(
        model, chat, encoder, role, content, &local,
        max_code_units - (*position - start), finished, workspace);
    *position = rest_length + local;
  }
  return status;
}

udontokenizersStatus_t udontokenizersEncoderAppendChatTurnRaw(
    const udontokenizers_model_t *model,
    const udontokenizers_chat_template_t *chat,
    udontokenizers_encoder_t *encoder, int32_t previous_role, int32_t role,
    udon_string_t content, int32_t *workspace) {
  int32_t position = 0;
  int32_t finished = 0;
  return udontokenizersEncoderAppendChatTurnPartRaw(
      model, chat, encoder, previous_role, role, content, &position,
      UDONTOKENIZERS_UNBOUNDED, &finished, workspace);
}

udontokenizersStatus_t udontokenizersEncoderAppendChatGenerationPromptRaw(
    const udontokenizers_model_t *model,
    const udontokenizers_chat_template_t *chat,
    udontokenizers_encoder_t *encoder, int32_t *workspace) {
  int32_t position = 0;
  if (!chat || !chat->code_units || chat->generation_prompt_length < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  if (!chat->generation_prompt_length)
    return UDONTOKENIZERS_STATUS_SUCCESS;
  return encoder_append(model, encoder, (udon_string_t)0,
                        chat->code_units + chat->generation_prompt_offset,
                        chat->generation_prompt_length, 1, workspace, &position,
                        UDONTOKENIZERS_UNBOUNDED);
}

static udontokenizersStatus_t emit_unit(udontokenizers_decoder_t *decoder,
                                        int32_t *output, int32_t unit) {
  if (decoder->count >= decoder->capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  output[decoder->count++] = unit;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

static udontokenizersStatus_t emit_scalar(udontokenizers_decoder_t *decoder,
                                          int32_t *output, int32_t scalar) {
  udontokenizersStatus_t status;
  if (scalar < 0x10000)
    return emit_unit(decoder, output, scalar);
  status = emit_unit(decoder, output, 0xd800 + ((scalar - 0x10000) >> 10));
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    status = emit_unit(decoder, output, 0xdc00 + ((scalar - 0x10000) & 0x3ff));
  return status;
}

/* A byte-fallback run that is not valid UTF-8 decodes to one replacement
 * character per byte. Rewrite the run's output from its first unit. */
static udontokenizersStatus_t invalidate_run(udontokenizers_decoder_t *decoder,
                                             int32_t *output) {
  int32_t index;
  if (decoder->run_start + decoder->run_bytes > decoder->capacity)
    return UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
  for (index = 0; index < decoder->run_bytes; ++index)
    output[decoder->run_start + index] = UDONTOKENIZERS_REPLACEMENT_CHARACTER;
  decoder->count = decoder->run_start + decoder->run_bytes;
  decoder->run_invalid = 1;
  decoder->pending_remaining = 0;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

/* Ends an open byte run. An incomplete UTF-8 sequence at its end is invalid:
 * a byte-fallback run then becomes one U+FFFD per byte, a ByteLevel run
 * gets one U+FFFD for the incomplete sequence. */
static udontokenizersStatus_t end_run(udontokenizers_decoder_t *decoder,
                                      int32_t *output) {
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (decoder->run_bytes && decoder->pending_remaining) {
    if (decoder->run_byte_level)
      status = emit_unit(decoder, output, UDONTOKENIZERS_REPLACEMENT_CHARACTER);
    else if (!decoder->run_invalid)
      status = invalidate_run(decoder, output);
  }
  decoder->run_bytes = 0;
  decoder->run_invalid = 0;
  decoder->run_byte_level = 0;
  decoder->pending_remaining = 0;
  return status;
}

/* Makes every written unit final. Called only while no byte-fallback run is
 * open; an open ByteLevel run has written nothing yet. The leading strip is
 * decided here, on units that can no longer change: while it is still pending
 * no unit is final yet, so removing a leading unit moves only the units of this
 * call. */
static void finalize_units(const udontokenizers_model_t *model,
                           udontokenizers_decoder_t *decoder, int32_t *output) {
  while (decoder->strip_pending > 0 && decoder->count > 0) {
    int32_t index;
    if (output[0] != model->decoder_strip_scalar) {
      decoder->strip_pending = 0;
      break;
    }
    for (index = 1; index < decoder->count; ++index)
      output[index - 1] = output[index];
    --decoder->count;
    --decoder->strip_pending;
  }
  decoder->final_count = decoder->count;
}

/* Starts a UTF-8 sequence at `byte`: emits an ASCII byte, holds a valid
 * leading byte with the range of its first continuation byte, and returns 0
 * for a byte that cannot start a sequence. */
static int32_t start_sequence(udontokenizers_decoder_t *decoder,
                              int32_t *output, int32_t byte,
                              udontokenizersStatus_t *status) {
  decoder->pending_lower = 0x80;
  decoder->pending_upper = 0xbf;
  if (byte <= 0x7f) {
    *status = emit_unit(decoder, output, byte);
  } else if (byte >= 0xc2 && byte <= 0xdf) {
    decoder->pending_scalar = byte & 0x1f;
    decoder->pending_remaining = 1;
  } else if (byte >= 0xe0 && byte <= 0xef) {
    /* Selects, not branches: Udon lowers no switch over a narrowed byte. */
    decoder->pending_scalar = byte & 0x0f;
    decoder->pending_remaining = 2;
    decoder->pending_lower = byte == 0xe0 ? 0xa0 : 0x80;
    decoder->pending_upper = byte == 0xed ? 0x9f : 0xbf;
  } else if (byte >= 0xf0 && byte <= 0xf4) {
    decoder->pending_scalar = byte & 0x07;
    decoder->pending_remaining = 3;
    decoder->pending_lower = byte == 0xf0 ? 0x90 : 0x80;
    decoder->pending_upper = byte == 0xf4 ? 0x8f : 0xbf;
  } else {
    return 0;
  }
  return 1;
}

/* One byte of a ByteLevel token. Hugging Face joins the bytes of all tokens
 * and decodes them with String::from_utf8_lossy, which replaces each maximal
 * invalid subsequence with one U+FFFD: a byte that cannot start a sequence,
 * or the valid start of a sequence that the next byte does not continue (that
 * byte is then decoded again). Nothing is written for the bytes of an
 * incomplete sequence, so every written unit is final. */
static udontokenizersStatus_t
decode_level_byte(udontokenizers_decoder_t *decoder, int32_t *output,
                  int32_t byte) {
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (decoder->run_bytes && !decoder->run_byte_level) {
    status = end_run(decoder, output);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return status;
  }
  decoder->run_byte_level = 1;
  ++decoder->run_bytes;
  if (decoder->pending_remaining) {
    if (byte >= decoder->pending_lower && byte <= decoder->pending_upper) {
      decoder->pending_scalar = (decoder->pending_scalar << 6) | (byte & 0x3f);
      decoder->pending_lower = 0x80;
      decoder->pending_upper = 0xbf;
      if (--decoder->pending_remaining)
        return UDONTOKENIZERS_STATUS_SUCCESS;
      return emit_scalar(decoder, output, decoder->pending_scalar);
    }
    decoder->pending_remaining = 0;
    status = emit_unit(decoder, output, UDONTOKENIZERS_REPLACEMENT_CHARACTER);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return status;
  }
  if (!start_sequence(decoder, output, byte, &status))
    status = emit_unit(decoder, output, UDONTOKENIZERS_REPLACEMENT_CHARACTER);
  return status;
}

static udontokenizersStatus_t decode_byte(udontokenizers_decoder_t *decoder,
                                          int32_t *output, int32_t byte) {
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (decoder->run_bytes && decoder->run_byte_level) {
    status = end_run(decoder, output);
    if (status != UDONTOKENIZERS_STATUS_SUCCESS)
      return status;
  }
  if (!decoder->run_bytes)
    decoder->run_start = decoder->count;
  ++decoder->run_bytes;
  if (decoder->run_invalid)
    return emit_unit(decoder, output, UDONTOKENIZERS_REPLACEMENT_CHARACTER);
  if (decoder->pending_remaining) {
    if (byte < decoder->pending_lower || byte > decoder->pending_upper)
      return invalidate_run(decoder, output);
    decoder->pending_scalar = (decoder->pending_scalar << 6) | (byte & 0x3f);
    decoder->pending_lower = 0x80;
    decoder->pending_upper = 0xbf;
    if (--decoder->pending_remaining)
      return UDONTOKENIZERS_STATUS_SUCCESS;
    return emit_scalar(decoder, output, decoder->pending_scalar);
  }
  if (!start_sequence(decoder, output, byte, &status))
    return invalidate_run(decoder, output);
  return status;
}

udontokenizersStatus_t udontokenizersDecoderBeginRaw(
    const udontokenizers_model_t *model, udontokenizers_decoder_t *decoder,
    int32_t *output, int32_t output_capacity, int32_t skip_special_tokens) {
  if (!model || !decoder || !output || output_capacity < 0)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  decoder->count = 0;
  decoder->capacity = output_capacity;
  decoder->skip_special_tokens = skip_special_tokens ? 1 : 0;
  decoder->final_count = 0;
  decoder->strip_pending = 0;
  decoder->run_start = 0;
  decoder->run_bytes = 0;
  decoder->run_invalid = 0;
  decoder->pending_scalar = 0;
  decoder->pending_remaining = 0;
  decoder->pending_lower = 0x80;
  decoder->pending_upper = 0xbf;
  decoder->status = UDONTOKENIZERS_STATUS_SUCCESS;
  decoder->run_byte_level = 0;
  if (model->vocab_count <= 0 || !model->piece_offsets ||
      !model->piece_code_units || !model->piece_kinds ||
      model->decoder_strip_scalar < -1 ||
      model->decoder_strip_scalar > 0xffff || model->decoder_strip_count < 0) {
    decoder->status = UDONTOKENIZERS_STATUS_INVALID_MODEL;
    return UDONTOKENIZERS_STATUS_INVALID_MODEL;
  }
  if (model->decoder_strip_scalar >= 0)
    decoder->strip_pending = model->decoder_strip_count;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}

udontokenizersStatus_t
udontokenizersDecoderAppendRaw(const udontokenizers_model_t *model,
                               udontokenizers_decoder_t *decoder,
                               int32_t token_id, int32_t *output) {
  int32_t kind;
  udontokenizersStatus_t status = UDONTOKENIZERS_STATUS_SUCCESS;
  if (!model || !decoder || !output)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  if (decoder->status != UDONTOKENIZERS_STATUS_SUCCESS)
    return (udontokenizersStatus_t)decoder->status;
  if (token_id < 0 || token_id >= model->vocab_count) {
    decoder->status = UDONTOKENIZERS_STATUS_INVALID_TOKEN;
    return UDONTOKENIZERS_STATUS_INVALID_TOKEN;
  }
  kind = model->piece_kinds[token_id];
  if ((kind == UDONTOKENIZERS_PIECE_SPECIAL ||
       kind == UDONTOKENIZERS_PIECE_SPECIAL_BYTES) &&
      decoder->skip_special_tokens)
    return UDONTOKENIZERS_STATUS_SUCCESS;
  if (kind >= 0) {
    status = decode_byte(decoder, output, kind & 0xff);
  } else if (kind == UDONTOKENIZERS_PIECE_BYTES ||
             kind == UDONTOKENIZERS_PIECE_SPECIAL_BYTES) {
    const uint16_t *code_units = model->piece_code_units;
    int32_t index = model->piece_offsets[token_id];
    int32_t end = model->piece_offsets[token_id + 1];
    for (; index < end && status == UDONTOKENIZERS_STATUS_SUCCESS; ++index)
      status = decode_level_byte(decoder, output, code_units[index] & 0xff);
    if (status == UDONTOKENIZERS_STATUS_SUCCESS)
      finalize_units(model, decoder, output);
  } else {
    status = end_run(decoder, output);
    if (status == UDONTOKENIZERS_STATUS_SUCCESS) {
      const uint16_t *code_units = model->piece_code_units;
      int32_t index = model->piece_offsets[token_id];
      int32_t end = model->piece_offsets[token_id + 1];
      int32_t count = decoder->count;
      if (end - index > decoder->capacity - count) {
        status = UDONTOKENIZERS_STATUS_OUTPUT_TOO_SMALL;
      } else {
        for (; index < end; ++index)
          output[count++] = code_units[index];
        decoder->count = count;
        finalize_units(model, decoder, output);
      }
    }
  }
  if (status != UDONTOKENIZERS_STATUS_SUCCESS)
    decoder->status = status;
  return status;
}

udontokenizersStatus_t
udontokenizersDecoderStepRaw(const udontokenizers_model_t *model,
                             udontokenizers_decoder_t *decoder,
                             int32_t token_id, int32_t *output,
                             int32_t *chunk_offset, int32_t *chunk_length) {
  int32_t before;
  udontokenizersStatus_t status;
  if (!decoder || !chunk_offset || !chunk_length)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  before = decoder->final_count;
  *chunk_offset = before;
  *chunk_length = 0;
  status = udontokenizersDecoderAppendRaw(model, decoder, token_id, output);
  if (status == UDONTOKENIZERS_STATUS_SUCCESS)
    *chunk_length = decoder->final_count - before;
  return status;
}

udontokenizersStatus_t
udontokenizersDecoderFinishRaw(const udontokenizers_model_t *model,
                               udontokenizers_decoder_t *decoder,
                               int32_t *output, int32_t *output_count) {
  udontokenizersStatus_t status;
  if (!model || !decoder || !output || !output_count)
    return UDONTOKENIZERS_STATUS_INVALID_ARGUMENT;
  if (decoder->status != UDONTOKENIZERS_STATUS_SUCCESS)
    return (udontokenizersStatus_t)decoder->status;
  status = end_run(decoder, output);
  if (status != UDONTOKENIZERS_STATUS_SUCCESS) {
    decoder->status = status;
    return status;
  }
  finalize_units(model, decoder, output);
  *output_count = decoder->count;
  return UDONTOKENIZERS_STATUS_SUCCESS;
}
