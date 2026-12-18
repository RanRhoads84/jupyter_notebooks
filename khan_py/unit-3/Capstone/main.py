'''
Functions from the Virus lib
    spread() - Randomly determines how quickly the virus spreads
    recover() - Determines recovery rate
'''

import virus


newly_recovered = 0
recovered = 0
population = 10_000
infected = 1
can_catch_virus = population - infected - recovered
contacts_per_day = 10


for day in range(90):
    # Infected chickens spread the virus to those who haven't already had it.
    newly_infected = virus.spread(
        infected, can_catch_virus, population, contacts_per_day
    )
    infected = infected + newly_infected
    can_catch_virus = can_catch_virus - newly_infected

    print(str(infected) + " chickens infected.")



for day in range(90):
    # Recovery
    newly_recovered = virus.recover(newly_recovered)
    recovered = newly_recovered + recovered

    print(newly_recovered)




print("----------")
print(str(population - can_catch_virus) + " chickens caught the virus.")
