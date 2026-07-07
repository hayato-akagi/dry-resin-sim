FROM python:3.12-slim

ENV MPLBACKEND=Agg

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[test]"

COPY . .

ENTRYPOINT ["pytest"]
CMD ["-v", "tests/"]
