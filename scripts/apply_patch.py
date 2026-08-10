#!/usr/bin/env python
import argparse
from aarr.io import apply_patch
p=argparse.ArgumentParser(); p.add_argument('model'); p.add_argument('patch'); p.add_argument('output'); a=p.parse_args()
apply_patch(a.model,a.patch,a.output); print(a.output)
