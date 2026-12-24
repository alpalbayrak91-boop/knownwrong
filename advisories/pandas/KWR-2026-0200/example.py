from io import StringIO
import pandas as pd

html = (
    '<table><tbody><tr><td>'
    '<table id="inner"><thead><tr><th>A</th><th>B</th></tr></thead>'
    '<tbody><tr><td>1</td><td>2</td></tr></tbody></table>'
    '</td></tr></tbody></table>'
)
df = pd.read_html(StringIO(html), flavor="bs4", attrs={"id": "inner"})[0]
print(df.values.tolist())
