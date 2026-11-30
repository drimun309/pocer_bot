# Third-party sources

`hellomate2/gto-poker-overlay`, revision `e4b8791dc1bbbfcf4c92fff79a83821ee0194fc3`, provides the imported approximate heads-up MCCFR blueprint and its independently executed reference loader. Its policy data retain the original source, checksum, game configuration, and quality label in `data/preflop/manifest.json`. The MIT notice is in `licenses/gto-blueprint-MIT.txt` and in the ignored source checkout. Source: https://github.com/hellomate2/gto-poker-overlay.

TexasSolver 0.2.0 is an external AGPL-3.0 console executable, installed separately under the ignored `.tools/texassolver/` directory. It is not embedded into the Python/JavaScript code. Source and license: https://github.com/bupticybee/TexasSolver/tree/v0.2.0.

The arena's own rules are read from the pinned `soadiv/room` checkout at revision `1189a3f58af5efa97df68463ad0839231cc88a08`, under `.reference/room/`. Source: https://github.com/soadiv/room.
