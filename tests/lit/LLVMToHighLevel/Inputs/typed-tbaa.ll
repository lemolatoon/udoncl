define i32 @typed_alias_metadata(i32 %value) {
entry:
  %storage = alloca [4 x i32], align 4
  %element = getelementptr [4 x i32], ptr %storage, i32 0, i32 1
  store i32 %value, ptr %element, align 4, !tbaa !3
  %result = load i32, ptr %element, align 4, !tbaa !3
  ret i32 %result
}
!0 = !{!"Simple C/C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"int", !1, i64 0}
!3 = !{!2, !2, i64 0}
