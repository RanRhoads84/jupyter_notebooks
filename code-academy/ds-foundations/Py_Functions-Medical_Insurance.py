'''
Objective of this project is passing variables directly into functions.
'''

# Create calculate_insurance_cost() function below:


def calculate_insurance_cost(name, age, sex, bmi, num_of_children, smoker):
    estimated_cost = round(250*age - 128*sex + 370*bmi +
                           425*num_of_children + 24000*smoker - 12500)
    print(
        f"The estimated insurance cost for {name} is {estimated_cost} dollars.")
    return estimated_cost


# Maria's health values
# age = 28
# sex = 0  # 0=female / 1=male
# bmi = 26.2
# num_of_children = 3
# smoker = 0  # 1=yes / 0=no
# Estimate Maria's insurance cost
maria_insurance_cost = calculate_insurance_cost("Maria", 28, 0, 26.2, 3, 0)

# Omar's health values
# age = 35
# sex = 1
# bmi = 22.2
# num_of_children = 0
# smoker = 1
# Estimate Omar's insurance cost
omar_insurance_cost = calculate_insurance_cost("Omar", 35, 1, 22.2, 0, 1)

# Self
# age = 44
# sex = 1
# bmi = 36
# num_children = 0
# smoker = 0
self_ins_cost = calculate_insurance_cost("Bob_Self", 44, 1, 36, 0, 0)
