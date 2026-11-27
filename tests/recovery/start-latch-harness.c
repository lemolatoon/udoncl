// Native oracle of start-latch.ll, original and recovered.
#include <stdio.h>
extern int fill(int seed);
extern int tail(int seed);
int main(void) {
  for (int seed = -20; seed <= 20; ++seed) {
    if (fill(seed) != 2 * seed + 1)
      return 1;
    if (tail(seed) != seed + 3)
      return 2;
    printf("%d %d %d\n", seed, fill(seed), tail(seed));
  }
  return 0;
}
