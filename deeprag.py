"""DeepRAG command line.

  python -m deeprag similar "question text"
  python -m deeprag similar --file question.txt [--representation raw] [--mode hybrid] [-k 5]
"""

import argparse
import sys

import config


def main():
    parser = argparse.ArgumentParser(prog="python -m deeprag")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("similar", help="find library problems with the same solution pattern")
    sim.add_argument("question", nargs="?", help="the question text")
    sim.add_argument("--file", help="read the question from this file instead")
    sim.add_argument("--representation", choices=config.REPRESENTATIONS, default="signature")
    sim.add_argument("--mode", choices=["bm25", "dense", "hybrid", "hybrid+rerank"],
                     default=config.DEFAULT_MODE)
    sim.add_argument("-k", type=int, default=config.TOP_K)
    args = parser.parse_args()

    if args.file:
        with open(args.file) as f:
            question = f.read()
    elif args.question:
        question = args.question
    else:
        sim.error("give the question text or --file")
    if not question.strip():
        sys.exit("empty question")

    from query import print_results, similar   # heavy imports only after argument parsing
    print_results(*similar(question, args.representation, args.mode, args.k))


if __name__ == "__main__":
    main()
