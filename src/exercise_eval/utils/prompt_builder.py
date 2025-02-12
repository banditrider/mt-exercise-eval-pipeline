"""Utility module for building prompts."""

from exercise_eval import get_project_root

# You can now import other modules like this:
# from exercise_eval.some_module import something
# from exercise_eval.utils.other_util import other_function


def main() -> None:
    """Run the main function to test imports."""
    print(f"Project root directory is: {get_project_root()}")
    print("Imports are working correctly!")


if __name__ == "__main__":
    main()
