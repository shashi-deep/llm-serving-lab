"""Show how often a semantic cache returns the wrong answer, at every threshold."""

from __future__ import annotations

from statistics import median

import semcache

KINDS = ("same", "swap", "negation", "scope", "number", "opposite", "object", "unrelated")


def main() -> None:
    lookups = semcache.look_up_all()

    print("The closest look-alikes. A cache would answer the second question with the first.\n")
    wrong = [x for x in lookups if x.question.kind != "same"]
    for x in sorted(wrong, key=lambda x: -x.similarity)[:4]:
        print(f"{x.similarity:.3f}  {x.match.text}\n       {x.question.text}")

    print("\nSimilarity to the closest cached question\n")
    print(f"{'kind':<12}{'questions':>9}{'median':>8}{'highest':>9}")
    for kind in KINDS:
        values = [x.similarity for x in lookups if x.question.kind == kind]
        print(f"{kind:<12}{len(values):>9}{median(values):>8.3f}{max(values):>9.3f}")

    print("\nOf 80 paraphrases (should hit) and 100 other questions (should not)\n")
    print("           threshold only                with the detail check")
    print("threshold  right  wrong  wrong/hits      right  wrong  wrong/hits")
    for threshold in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98):
        cells = []
        for guard in (None, semcache.details_agree):
            s = semcache.score(lookups, threshold, guard)
            cells.append(f"{s.right:>5}{s.wrong:>7}{s.wrong_share:>11.0%}")
        print(f"{threshold:<9.2f}{cells[0]}{'':>7}{cells[1]}")

    look_alikes = [x for x in lookups if x.question.kind not in ("same", "unrelated")]
    fooled = semcache.score(look_alikes, 0.80).wrong / len(look_alikes)
    hit = semcache.score(lookups, 0.80).hit_rate
    share = 0.05 * fooled / (0.05 * fooled + 0.50 * hit)
    print("\nReal traffic has fewer look-alikes. If they were 5% of questions and paraphrases 50%,")
    print(f"a threshold of 0.80 would still make {share:.0%} of cache hits wrong.")


if __name__ == "__main__":
    main()
