#!/usr/bin/env python
from aarr.cli import main
if __name__=='__main__': main(['analyze',*__import__('sys').argv[1:]])
