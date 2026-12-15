import fire
from . import api


def main():
    fire.Fire(
        {
            k: getattr(api, k.replace("-", "_"))
            for k in "inspect train encode decode compress evaluate benchmark compare".split()
        }
    )


if __name__ == "__main__":
    main()
