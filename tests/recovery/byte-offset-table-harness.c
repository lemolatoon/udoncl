// Native oracle of byte-offset-table.ll, original and recovered.
#include <stdio.h>
extern float second_row(int column);
extern float shifted(int column);
static const float table[8] = {0.0f,  1.5f,  2.5f,  3.5f,
                               10.0f, 11.5f, 12.5f, 13.5f};
int main(void) {
  for (int column = -8; column <= 8; ++column) {
    if (second_row(column) != table[4 + (column & 3)])
      return 1;
    if (shifted(column) != table[2 + (column & 3)])
      return 2;
    printf("%d %g %g\n", column, second_row(column), shifted(column));
  }
  return 0;
}
