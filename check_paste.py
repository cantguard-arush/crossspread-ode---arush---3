import re
import sys

ID_PATTERNS = [r"(AD|PD)_\d{3}", r"OAS3\d+", r"\d{3}_S_\d{4}", r"PPMI\d+"]


def scan(text):
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        for index, pattern in enumerate(ID_PATTERNS):
            if re.search(pattern, line):
                hits.append((number, index))
    return hits


if __name__ == "__main__":
    text = sys.stdin.read()
    hits = scan(text)
    if hits:
        for number, index in hits:
            sys.stderr.write(f"[CHECK PASTE] line {number} matches id pattern {index}; do not paste this output\n")
        sys.exit(1)
    sys.stdout.write(text)
