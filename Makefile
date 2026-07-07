.PHONY: build test simulate figures

build:
	docker compose build

test:
	docker compose run --rm test

simulate:
	docker compose run --rm simulate

figures:
	docker compose run --rm figures
