// Native oracle of two-dimensional-table.ll, original and recovered.
#include <stdio.h>
extern float first_row(int column);
extern float second_row(int column);
static const float rows[2][4] = {{0.0f, 1.5f, 2.5f, 3.5f},
                                 {10.0f, 11.5f, 12.5f, 13.5f}};
int main(void) {
  for (int column = -8; column <= 8; ++column) {
    if (first_row(column) != rows[0][column & 3])
      return 1;
    if (second_row(column) != rows[1][column & 3])
      return 2;
    printf("%d %g %g\n", column, first_row(column), second_row(column));
  }
  return 0;
}
