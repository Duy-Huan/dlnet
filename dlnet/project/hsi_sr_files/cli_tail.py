def figures_main(argv: list[str] | None = None) -> int:
    from .figures import main

    return main(argv)


def split_main(argv: list[str] | None = None) -> int:
    from .split import main

    return main(argv)
