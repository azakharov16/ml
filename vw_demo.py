from vowpalwabbit import Workspace
vw = Workspace("--loss_function squared -q ab", quiet=True)
# arg_str options:
# --loss_function [squared logistic hinge poisson]
# -q ab apply cross-factors (by pairs)
# --cubic abc apply cross-factors (by triplets)
# --learning_rate
# --l1 / --l2 (can be applied together for ElasticNet)
# --adaptive
# --normalized
ex = vw.example("1 | price:10 income:3")
vw.learn(ex)
# print(vw.predict(ex))
# print(vw.get_sum_loss())
coef = vw.get_weight_from_name("price")
# Getting model coefficients from hashed feature names:
nsh = vw.hash_space('price')  # namespace hash
coef = vw.get_weight(vw.hash_feature('price', nsh))
# Output
vw.save('fin_model.vw')
# Load pre-trained model
vw2 = Workspace("-i fin_model.vw", quiet=True)
