# Continue statement example

cost_per_jar = 6.25
jars = 100

# Keep selling jars until inventory runs out.
while jars > 0:
    order = int(input("How many would you like? "))

    if order > jars:
        print("Unable to fulfill order.")
        print("We have " + str(jars) + " remaining.\n")
        continue

    cost = order * cost_per_jar
    if cost < 50:
        # Shipping cost is waived on $50+ orders.
        cost = cost + 5.99
    jars = jars - order

    print("Your total is $" + str(round(cost, 2)) +"\n")
    break
