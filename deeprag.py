"""DeepRAG command line.

  python -m deeprag similar "question text"
  python -m deeprag similar --file question.txt [--representation raw] [--mode hybrid] [-k 5]
  python -m deeprag agent "question text"     (or --file question.txt; --exclude-id taco-test-0123)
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

    ag = sub.add_parser("agent", help="retrieve, grade and (if needed) rewrite the signature once")
    ag.add_argument("question", nargs="?", help="the question text")
    ag.add_argument("--file", help="read the question from this file instead")
    ag.add_argument("--exclude-id", help="drop this library problem from the results (when it is the query)")
    args = parser.parse_args()

    if args.file:
        with open(args.file) as f:
            question = f.read()
    elif args.question:
        question = args.question
    else:
        parser.error("give the question text or --file")
    if not question.strip():
        sys.exit("empty question")

    if args.command == "agent":
        import agent
        from llm import DailyQuotaExceeded
        try:
            state = agent.run(question, args.exclude_id)
        except DailyQuotaExceeded:
            sys.exit("Daily LLM quota reached; cached steps are kept, re-run tomorrow "
                     "(quota resets at midnight Pacific time).")
        agent.print_trace(state)
        return

    from query import print_results, similar   # heavy imports only after argument parsing
    print_results(*similar(question, args.representation, args.mode, args.k))


if __name__ == "__main__":
    main()
