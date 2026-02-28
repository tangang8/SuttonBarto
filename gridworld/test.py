

import numpy as np
         

def main():

    a = np.full((5, 5, 3), 1/3)
    print(np.argmax(a[0][0]))


if __name__ == "__main__":
    main()