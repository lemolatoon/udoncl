define i32 @nowrap() {
entry:
%a = alloca [4 x i32], align 16
%p = getelementptr nuw [4 x i32], ptr %a, i32 0, i32 2
store i32 7, ptr %p, align 4
%value = load i32, ptr %p, align 4
ret i32 %value
}
