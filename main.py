"""
Drug Design Pipeline — CLI Entry Point
========================================
Usage:
    python main.py --disease cancer
    python main.py --disease diabetes --top-k1 5 --top-k2 5 --n-gen 40
    python main.py --disease malaria --use-lstm
    python main.py --disease alzheimers --output-dir results/

Supported diseases: cancer, diabetes, alzheimers, malaria, tuberculosis
"""

import argparse
import sys
import os

# Make sure src/ is importable
sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import DrugDesignPipeline


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI-Powered Drug Design Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --disease cancer
  python main.py --disease malaria --top-k1 3 --n-gen 50 --top-k2 3
  python main.py --disease alzheimers --use-lstm
        """
    )
    parser.add_argument(
        "--disease", type=str, required=True,
        choices=["cancer", "diabetes", "alzheimers", "malaria", "tuberculosis"],
        help="Target disease"
    )
    parser.add_argument(
        "--top-k1", type=int, default=5,
        help="Top-K molecules to select in Round 1 (default: 5)"
    )
    parser.add_argument(
        "--n-gen", type=int, default=30,
        help="Number of molecules to generate (default: 30)"
    )
    parser.add_argument(
        "--top-k2", type=int, default=5,
        help="Top-K molecules to select in Round 2 (default: 5)"
    )
    parser.add_argument(
        "--use-lstm", action="store_true",
        help="Enable LSTM-based SMILES generation (requires PyTorch)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory to save results and plots (default: outputs/)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--show-tree", action="store_true",
        help="Print decision tree rules after training"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "★"*60)
    print("  AI-Powered Drug Design Pipeline")
    print("★"*60)
    print(f"  Disease   : {args.disease.upper()}")
    print(f"  Round1 K  : {args.top_k1}")
    print(f"  Generated : {args.n_gen}")
    print(f"  Round2 K  : {args.top_k2}")
    print(f"  LSTM      : {'Yes' if args.use_lstm else 'No'}")
    print(f"  Output    : {args.output_dir}/")
    print("★"*60)

    pipeline = DrugDesignPipeline(
        disease      = args.disease,
        top_k_round1 = args.top_k1,
        n_generated  = args.n_gen,
        top_k_round2 = args.top_k2,
        use_lstm     = args.use_lstm,
        output_dir   = args.output_dir,
        random_seed  = args.seed,
    )

    results = pipeline.run()

    if args.show_tree:
        pipeline.dt_model.print_tree_rules()

    print("\n[Done] Results saved to:", args.output_dir)
    return results


if __name__ == "__main__":
    main()
