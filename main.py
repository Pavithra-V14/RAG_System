import os
from dotenv import load_dotenv

load_dotenv(override=True)
def main():
    print(os.getenv("PINECONE_INDEX"))


if __name__ == "__main__":
    main()
