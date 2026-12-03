from src.models.fc import FC_NN
from src.models.lenet import LeNet

# The original maps names to import paths; here we map straight to the classes.
MODELS_DICT = {
    "LeNet": LeNet,
}
