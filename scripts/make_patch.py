#!/usr/bin/env python
from aarr.cli import main
if __name__=='__main__': main(['patch',*__import__('sys').argv[1:]])
