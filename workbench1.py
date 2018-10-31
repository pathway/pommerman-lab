
sub_rewards_factors = [ ('survival-time', 0.25), ('valid_anxious', 0.5), ('std', 0.05), ]

str="0.25*survival-time+0.5*valid_anxious+0.05*std"

parts = str.split("+")
print(parts)

facts=[]

for part in parts:
    pair = part.split("*")
    print(pair)
    factor = float(pair[0])
    label = pair[1]

    facts.append( (label,factor))

print(facts)
