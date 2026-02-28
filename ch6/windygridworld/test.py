def intToRoman(num: int) -> str:
    value_to_symbol = {
        1: 'I',
        5: 'V',
        10: 'X',
        50: 'L',
        100: 'C',
        500: 'D', 
        1000: 'M'
    }

    def digitToRoman(digit): 
        if digit == 0: 
            return '' 
        elif digit <= 3: 
            return digit * value_to_symbol[divisor]
        elif digit == 4: 
            return value_to_symbol[divisor] + value_to_symbol[5*divisor]
        elif digit == 5: 
            return value_to_symbol[5*divisor]
        elif digit <= 8: 
            return (value_to_symbol[5*divisor] + digit * value_to_symbol[divisor])
        else: 
            return value_to_symbol[divisor] + value_to_symbol[10*divisor]


    roman = '' 
    divisor = 1000 
    while divisor > 1: 
        digit = int(num // divisor)
        num = num % divisor 
        roman += digitToRoman(digit)
        
        divisor /= 10
    roman += digitToRoman(digit) 
    return roman 


def main(): 
    print(intToRoman(58))

if __name__ == '__main__':
    main()