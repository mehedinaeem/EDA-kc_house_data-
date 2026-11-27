#!/usr/bin/env python3
"""Create an explicitly synthetic CNN educational study, never actual student data."""
import argparse
from edugaze.education.demo import save_demo

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='data/educational/synthetic/cnn_demo')
    args=parser.parse_args()
    demo=save_demo(args.out)
    print(f'SYNTHETIC DEMO saved to {args.out}: artificial gaze, timings, scores and two diagram versions. No student-learning conclusion.')
