; Loops whose latch compares the index with `!=`, as clang emits
;   do { values[i] = seed + i; ++i; } while (i != 16);
;   for (i = 0; i != 16; ++i) sum += values[i];
; Each latch exits on `icmp eq` of the incremented index and 16. A third loop
; continues on `icmp ne` of the index itself and 7, so its last iteration has
; the index 7.
@values = internal unnamed_addr global [16 x i32] zeroinitializer, align 4

define i32 @fill(i32 %seed) {
entry:
  br label %store

store:
  %index = phi i32 [ 0, %entry ], [ %next, %store ]
  %value = add nsw i32 %index, %seed
  %slot = getelementptr inbounds nuw [4 x i8], ptr @values, i32 %index
  store i32 %value, ptr %slot, align 4
  %next = add nuw nsw i32 %index, 1
  %done = icmp eq i32 %next, 16
  br i1 %done, label %sum, label %store

sum:
  %total = phi i32 [ %added, %sum ], [ 0, %store ]
  %at = phi i32 [ %following, %sum ], [ 0, %store ]
  %read = getelementptr inbounds nuw [4 x i8], ptr @values, i32 %at
  %element = load i32, ptr %read, align 4
  %added = add nsw i32 %element, %total
  %following = add nuw nsw i32 %at, 1
  %finished = icmp eq i32 %following, 16
  br i1 %finished, label %exit, label %sum

exit:
  ret i32 %added
}

define i32 @prefix(i32 %seed) {
entry:
  %ignored = call i32 @fill(i32 %seed)
  br label %body

body:
  %index = phi i32 [ 0, %entry ], [ %next, %body ]
  %total = phi i32 [ 0, %entry ], [ %added, %body ]
  %read = getelementptr inbounds nuw [4 x i8], ptr @values, i32 %index
  %element = load i32, ptr %read, align 4
  %added = add nsw i32 %element, %total
  %next = add nuw nsw i32 %index, 1
  %more = icmp ne i32 %index, 7
  br i1 %more, label %body, label %exit

exit:
  ret i32 %added
}
