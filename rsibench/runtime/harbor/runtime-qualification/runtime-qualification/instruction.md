Use your file tools to create `/app/rsibench-qualified.txt` with exactly this
single line:

RSIBench runtime qualified

The file must end with exactly one newline byte, so `wc -l` reports `1`. Do not
remove that final newline if a file-reading tool displays an apparent blank
line after the content. Read the file back to verify it, then finish.
