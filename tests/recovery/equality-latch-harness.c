// Native oracle of equality-latch.ll, original and recovered.
#include <stdio.h>
extern int fill(int seed);
extern int prefix(int seed);
int main(void) {
  for (int seed = -20; seed <= 20; ++seed) {
    if (fill(seed) != 16 * seed + 120)
      return 1;
    if (prefix(seed) != 8 * seed + 28)
      return 2;
    printf("%d %d %d\n", seed, fill(seed), prefix(seed));
  }
  return 0;
}
