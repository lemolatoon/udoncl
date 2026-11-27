; A constant float table read at a constant offset plus a run-time index.
; clang emits `sites[4 + (column & 3)]` as a GEP of four-byte elements by the
; index followed by a constant i8 GEP of 16 bytes (four elements).
@sites = internal unnamed_addr constant [8 x float] [float 0.000000e+00, float 1.500000e+00, float 2.500000e+00, float 3.500000e+00, float 1.000000e+01, float 1.150000e+01, float 1.250000e+01, float 1.350000e+01], align 4

define float @second_row(i32 %column) {
entry:
  %masked = and i32 %column, 3
  %site = getelementptr inbounds nuw [4 x i8], ptr @sites, i32 %masked
  %row = getelementptr inbounds nuw i8, ptr %site, i32 16
  %value = load float, ptr %row, align 4
  ret float %value
}

; `const float *start = sites + 2; start[column & 3]`: the constant i8 GEP of
; 8 bytes comes first.
define float @shifted(i32 %column) {
entry:
  %masked = and i32 %column, 3
  %site = getelementptr inbounds nuw [4 x i8], ptr getelementptr inbounds nuw (i8, ptr @sites, i32 8), i32 %masked
  %value = load float, ptr %site, align 4
  ret float %value
}
