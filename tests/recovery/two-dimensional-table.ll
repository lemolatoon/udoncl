; A two-dimensional constant float table read at a constant row and a
; run-time column, as clang emits `rows[1][column & 3]`: the row is an i8 GEP
; of 16 bytes, the column a GEP of four-byte elements.
@rows = internal unnamed_addr constant [2 x [4 x float]] [[4 x float] [float 0.000000e+00, float 1.500000e+00, float 2.500000e+00, float 3.500000e+00], [4 x float] [float 1.000000e+01, float 1.150000e+01, float 1.250000e+01, float 1.350000e+01]], align 4

define float @first_row(i32 %column) {
entry:
  %masked = and i32 %column, 3
  %site = getelementptr inbounds nuw [4 x i8], ptr @rows, i32 %masked
  %value = load float, ptr %site, align 4
  ret float %value
}

define float @second_row(i32 %column) {
entry:
  %masked = and i32 %column, 3
  %site = getelementptr inbounds nuw [4 x i8], ptr getelementptr inbounds nuw (i8, ptr @rows, i32 16), i32 %masked
  %value = load float, ptr %site, align 4
  ret float %value
}
