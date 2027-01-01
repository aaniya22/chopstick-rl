using NUnit.Framework;
using UnityEngine;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Tests.EditMode
{
    public class RewardCalculatorTests
    {
        private GameObject root;
        private EpisodeConfig episodeConfig;
        private RocketPhysicsConfig physicsConfig;
        private RocketPhysics rocket;
        private RewardCalculator calculator;

        [SetUp]
        public void SetUp()
        {
            root = new GameObject("RewardTestRoot");
            var body = root.AddComponent<Rigidbody>();
            rocket = root.AddComponent<RocketPhysics>();

            physicsConfig = ScriptableObject.CreateInstance<RocketPhysicsConfig>();
            episodeConfig = ScriptableObject.CreateInstance<EpisodeConfig>();

            rocket.Configure(physicsConfig, null);
            rocket.ResetTo(new Vector3(18f, 200f, 0f), Quaternion.Euler(0f, 0f, 3f));
            body.linearVelocity = new Vector3(1f, -10f, -0.5f);
            body.angularVelocity = new Vector3(0.05f, 0f, -0.02f);

            calculator = root.AddComponent<RewardCalculator>();
            calculator.Configure(episodeConfig, rocket, new Vector3(18f, 74f, 0f));
        }

        [TearDown]
        public void TearDown()
        {
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(physicsConfig);
            Object.DestroyImmediate(episodeConfig);
        }

        [Test]
        public void ComputeStep_ComponentsSumToStepReward()
        {
            float stepReward = calculator.ComputeStep();

            float componentSum =
                calculator.ProgressReward
                + calculator.HorizontalReward
                + calculator.OrientationReward
                + calculator.VelocityReward
                + calculator.AngularReward
                + calculator.FuelReward
                + calculator.TimeReward
                + calculator.DescentReward
                + calculator.LateralVelocityReward;

            Assert.IsFalse(float.IsNaN(stepReward));
            Assert.IsFalse(float.IsInfinity(stepReward));
            Assert.AreEqual(stepReward, calculator.StepReward, 1e-6f);
            Assert.AreEqual(componentSum * episodeConfig.rewardScale, stepReward, 1e-5f,
                "Scaled reward components must sum to the returned step reward.");
        }
    }
}
