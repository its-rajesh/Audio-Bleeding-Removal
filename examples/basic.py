"""Minimal file-to-file example. Run after installing CleanBleed."""
import argparse
import cleanbleed as cb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", help="Multichannel WAV or ordered mono WAVs")
    parser.add_argument("-o", "--output", required=True, help="Output WAV")
    args = parser.parse_args()

    x, sr = cb.load(args.inputs)
    y = cb.debleed(x, sr, model="kamir")
    cb.save(args.output, y, sr)


if __name__ == "__main__":
    main()
