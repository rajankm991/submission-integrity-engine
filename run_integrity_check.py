"""Compatibility entry point required by the assignment."""
import sys
from main import menu, parser, run

if __name__ == '__main__':
    if len(sys.argv) == 1:
        menu()
    else:
        run(parser().parse_args())
