"""Shared pieces of the systems-biology connectors.

* :mod:`.expr`: a closed expression tree (numbers, symbols, a fixed operator
  set), compiled to closures over a value map. Model math is parsed into it and
  evaluated with that operator set only; nothing is ever passed to ``eval``.
* :mod:`.mathml`: MathML 2/3 content markup (the subset SBML Level 3 and
  CellML 2.0 allow) into :mod:`.expr`.
* :mod:`.formula`: PEtab math expressions (infix text) into :mod:`.expr`.
* :mod:`.ode`: an ODE right-hand side over named states, linearized through
  the shared service :mod:`gnn_connector.cir.linearize` with units from
  :mod:`gnn_connector.core.units`.
* :mod:`.xml`: the safe XML reader every connector here uses (defusedxml,
  DTDs and entities forbidden, size and element caps).
* :mod:`.rdf`: RDF/XML and N-Triples readers and a sorted N-Triples writer
  (SBOL, OMEX metadata); Turtle and JSON-LD go through a pinned tool.
* :mod:`.probe`: runs a connector's ``child.py`` probe in its pinned tool
  environment, in a lease.
"""
