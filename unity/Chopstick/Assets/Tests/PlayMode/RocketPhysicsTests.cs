using NUnit.Framework;
using UnityEngine;
using Chopstick.Control;
using Chopstick.Physics;

namespace Chopstick.Tests.PlayMode
{
    public class RocketPhysicsTests
    {
        private GameObject root;
        private Rigidbody body;
        private RocketPhysics rocket;
        private RocketPhysicsConfig config;
        private SimulationMode previousSimMode;

        [SetUp]
        public void SetUp()
        {
            previousSimMode = UnityEngine.Physics.simulationMode;
            UnityEngine.Physics.simulationMode = SimulationMode.Script;

            config = ScriptableObject.CreateInstance<RocketPhysicsConfig>();
            config.dragCoefficientArea = 0f;
            config.finDragArea = 0f;
            config.ignitionDelay = 0f;
            config.shutdownDelay = 0f;
            config.throttleSlewRate = 100f;
            config.gimbalSlewDegreesPerSecond = 1000f;

            root = new GameObject("RocketPhysicsTest");
            body = root.AddComponent<Rigidbody>();
            rocket = root.AddComponent<RocketPhysics>();
            rocket.ManualStepping = true;
            rocket.Configure(config, null);
            rocket.ResetTo(new Vector3(0f, 500f, 0f), Quaternion.identity);
        }

        [TearDown]
        public void TearDown()
        {
            UnityEngine.Physics.simulationMode = previousSimMode;
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(config);
        }

        private void StepSimulation(float dt, int steps)
        {
            for (int i = 0; i < steps; i++)
            {
                rocket.Step(dt);
                UnityEngine.Physics.Simulate(dt);
            }
        }

        [Test]
        public void FreeFall_MatchesHalfGT2WithinTolerance()
        {
            float dt = 0.01f;
            int steps = 100; // 1.0 second
            float t = dt * steps;
            float startY = rocket.transform.position.y;

            rocket.SetControl(RocketControl.Zero);
            StepSimulation(dt, steps);

            float expectedDrop = 0.5f * Mathf.Abs(config.gravity.y) * t * t;
            float actualDrop = startY - rocket.transform.position.y;

            Assert.AreEqual(expectedDrop, actualDrop, 0.2f,
                "Free-fall drop should match 1/2 g t^2 within tolerance.");
        }

        [Test]
        public void HoverThrottle_HoldsAltitude()
        {
            float dt = 0.01f;
            float hoverThrottle = config.HoverThrottle;
            float startY = rocket.transform.position.y;

            var control = RocketControl.Zero;
            control.throttle = hoverThrottle;
            rocket.SetControl(control);

            StepSimulation(dt, 100);

            Assert.AreEqual(startY, rocket.transform.position.y, 0.5f,
                "Hover throttle should hold altitude.");
        }

        [Test]
        public void RcsSigns_MatchDocumentedAxes()
        {
            float dt = 0.01f;

            // +X pitch
            rocket.ResetTo(new Vector3(0f, 500f, 0f), Quaternion.identity);
            var pitchCtrl = RocketControl.Zero;
            pitchCtrl.rcsPitch = 1f;
            rocket.SetControl(pitchCtrl);
            StepSimulation(dt, 20);
            Assert.Greater(body.angularVelocity.x, 0f, "Positive rcsPitch must produce +X angular velocity.");

            // +Z yaw
            rocket.ResetTo(new Vector3(0f, 500f, 0f), Quaternion.identity);
            var yawCtrl = RocketControl.Zero;
            yawCtrl.rcsYaw = 1f;
            rocket.SetControl(yawCtrl);
            StepSimulation(dt, 20);
            Assert.Greater(body.angularVelocity.z, 0f, "Positive rcsYaw must produce +Z angular velocity.");

            // +Y roll
            rocket.ResetTo(new Vector3(0f, 500f, 0f), Quaternion.identity);
            var rollCtrl = RocketControl.Zero;
            rollCtrl.rcsRoll = 1f;
            rocket.SetControl(rollCtrl);
            StepSimulation(dt, 20);
            Assert.Greater(body.angularVelocity.y, 0f, "Positive rcsRoll must produce +Y angular velocity.");
        }

        [Test]
        public void Gimbal_ProducesTorqueAndNonZeroAngularVelocity()
        {
            float dt = 0.01f;
            var ctrl = RocketControl.Zero;
            ctrl.throttle = 0.5f;
            ctrl.gimbalX = 1f;
            rocket.SetControl(ctrl);

            StepSimulation(dt, 20);

            Assert.Greater(body.angularVelocity.magnitude, 0f,
                "Non-zero gimbal with throttle must produce angular velocity.");
        }

        [Test]
        public void FuelFlow_ConsumesFuelAndCutsThrustAtEmpty()
        {
            config.propellantMass = 100f;
            rocket.Configure(config, null);
            rocket.ResetTo(new Vector3(0f, 500f, 0f), Quaternion.identity);

            var ctrl = RocketControl.Zero;
            ctrl.throttle = 1f;
            rocket.SetControl(ctrl);

            float initialFuel = rocket.FuelRemaining;
            StepSimulation(0.01f, 500);

            Assert.Less(rocket.FuelRemaining, initialFuel, "Fuel must decrease while thrusting.");
            if (rocket.FuelRemaining <= 0f)
            {
                Assert.AreEqual(Vector3.zero, rocket.LastThrustForce,
                    "Thrust must cut off when propellant is empty.");
            }
        }

        [Test]
        public void GridFins_ZeroTorqueAtZeroDynamicPressure()
        {
            float dt = 0.01f;
            config.gravity = Vector3.zero;
            rocket.Configure(config, null);
            rocket.ResetTo(new Vector3(0f, 500f, 0f), Quaternion.identity);
            var ctrl = RocketControl.Zero;
            ctrl.finPitch = 1f;
            ctrl.finYaw = 1f;
            rocket.SetControl(ctrl);

            StepSimulation(dt, 20);

            Assert.AreEqual(0f, rocket.DynamicPressure, 1e-6f);
            Assert.AreEqual(0f, body.angularVelocity.magnitude, 1e-5f,
                "Grid-fin torque must be zero at zero dynamic pressure.");
        }
    }
}
