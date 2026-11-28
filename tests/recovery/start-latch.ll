; Two-iteration loops whose latch compares the index with its start, as clang
; emits `for (unsigned row = 0; row < 2u; ++row)` at -O1: the first loop of
; @fill continues while the index equals its start 0, so its index is 0 and
; then 1. Its second loop continues while the incremented index equals 1, and
; @tail exits on `icmp ne` of the index and its start 2 (indices 2 and 3).
@values = internal unnamed_addr global [4 x i32] zeroinitializer, align 4

define i32 @fill(i32 %seed) {
entry:
  br label %store

store:
  %row = phi i32 [ 0, %entry ], [ %next, %store ]
  %value = add nsw i32 %row, %seed
  %slot = getelementptr inbounds nuw [4 x i8], ptr @values, i32 %row
  store i32 %value, ptr %slot, align 4
  %next = add nuw nsw i32 %row, 1
  %again = icmp eq i32 %row, 0
  br i1 %again, label %store, label %sum

sum:
  %total = phi i32 [ %added, %sum ], [ 0, %store ]
  %at = phi i32 [ %following, %sum ], [ 0, %store ]
  %read = getelementptr inbounds nuw [4 x i8], ptr @values, i32 %at
  %element = load i32, ptr %read, align 4
  %added = add nsw i32 %element, %total
  %following = add nuw nsw i32 %at, 1
  %more = icmp eq i32 %following, 1
  br i1 %more, label %sum, label %exit

exit:
  ret i32 %added
}

define i32 @tail(i32 %seed) {
entry:
  br label %body

body:
  %row = phi i32 [ 2, %entry ], [ %next, %body ]
  %value = add nsw i32 %row, %seed
  %slot = getelementptr inbounds nuw [4 x i8], ptr @values, i32 %row
  store i32 %value, ptr %slot, align 4
  %next = add nuw nsw i32 %row, 1
  %stop = icmp ne i32 %row, 2
  br i1 %stop, label %exit, label %body

exit:
  ret i32 %value
}
