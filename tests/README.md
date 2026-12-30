# tests

`python -m pytest` checks the scoring rule (including the worked example from the lesson), the cell matching, the ICC, the
tiling of large images, and that both ranges behave as promised. No data download is needed.

The page has its own tests in `web/test`. One of them scores all six demo regions and compares the result with Python.
