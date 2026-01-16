


#include "ParticleMethod.h"

int main()
{
    sk::ParticleMethod pm;
    pm.ReadModelData("./exportdata_code/teddy_chart_28_boundary.dat");
    pm.SetSimulationParameters();
    pm.Perform();

}


