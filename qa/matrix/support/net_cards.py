"""Shared test data for the support scripts."""

CARD = """paper:
  name: QA-MLP
  title: A tiny card for the QA matrix
  venue: none
  url: https://example.org/qa
  reported:
    - {params: 50}
input: {kind: vec, dims: [3]}
head: cls
classes: 2
architecture:
  - {id: h1, module: linear, args: {out: 8}}
  - {id: a1, module: act, args: {act: relu}}
training: {optimizer: adam, lr: 0.01, batch: 32, epochs: 3}
"""
