// Original example for sysml.v2.text (Apache-2.0): a vehicle with parts, ports,
// attributes and an operating state machine, in the style of the SysML v2
// release's vehicle examples.
package VehicleExample {
    private import ScalarValues::*;
    private import ISQ::*;
    private import SI::*;

    doc /* A vehicle whose operating modes are a state machine. */

    attribute def Start;
    attribute def Stop;
    attribute def Accelerate;
    attribute def Brake;
    attribute def Release;
    attribute def Fault;
    attribute def Reset;

    enum def GearKind {
        enum park;
        enum drive;
        enum reverse;
    }

    port def FuelPort {
        out attribute fuelFlow : Real;
    }

    part def Engine {
        attribute temperature : ThermodynamicTemperatureValue;
        port fuelIn : ~FuelPort;
    }

    part def FuelTank {
        attribute level : Real = 0.8;
        port fuelOut : FuelPort;
    }

    state def VehicleStates {
        doc /* Operating modes of the vehicle. */
        entry; then off;
        state off;
        state ready;
        state driving {
            entry; then cruising;
            state cruising;
            state braking;
            transition first cruising accept Brake then braking;
            transition first braking accept Release then cruising;
        }
        state fault {
            entry action logFault;
        }
        transition first off accept Start then ready;
        transition first ready accept Accelerate then driving;
        transition first driving accept Stop then ready;
        transition first ready accept Stop then off;
        transition first driving accept Fault then fault;
        transition first fault accept Reset if engineCool do action clearCodes then off;
    }

    part def Vehicle {
        attribute mass :> ISQ::mass = 1500 [kg];
        attribute speed : SpeedValue;
        attribute gear : GearKind = GearKind::park;
        attribute parked : Boolean = true;
        attribute plate : String;
        part engine : Engine;
        part tank : FuelTank;
        interface fuelLine connect tank.fuelOut to engine.fuelIn;
        exhibit state operation : VehicleStates;
        constraint massLimit { mass <= 2000 [kg] }
    }

    part vehicle : Vehicle;
}
