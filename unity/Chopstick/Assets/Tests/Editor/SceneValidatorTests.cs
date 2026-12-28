using NUnit.Framework;
using UnityEditor.SceneManagement;
using UnityEngine;
using Chopstick.Catching;
using Chopstick.Communication;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Tests
{
    public class SceneValidatorTests
    {
        private CatchConfig catchConfig;

        [SetUp]
        public void BuildValidScene()
        {
            EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            catchConfig = ScriptableObject.CreateInstance<CatchConfig>();

            GameObject simulation = new GameObject("Chopstick Simulation");
            simulation.AddComponent<ChopstickSimulation>();
            simulation.AddComponent<ChopstickBridge>();

            new GameObject("SuperHeavy");
            new GameObject(catchConfig.positivePivotName);
            new GameObject(catchConfig.negativePivotName);
            new GameObject(catchConfig.positiveArmTipName);
            new GameObject(catchConfig.negativeArmTipName);
            new GameObject(catchConfig.positivePinName);
            new GameObject(catchConfig.negativePinName);
        }

        [Test]
        public void ValidSceneHasNoErrors()
        {
            Assert.That(SceneValidator.CheckScene(catchConfig), Is.Empty);
        }

        [Test]
        public void RequiredTimestepIsAccepted()
        {
            Assert.That(SceneValidator.CheckTimestep(0.01f), Is.Empty);
        }

        [TestCase(0.02f)]
        [TestCase(float.NaN)]
        public void WrongTimestepIsReported(float timestep)
        {
            Assert.That(SceneValidator.CheckTimestep(timestep),
                Has.Some.Contains("Fixed Timestep"));
        }

        [Test]
        public void MissingCatchTargetIsReported()
        {
            Object.DestroyImmediate(GameObject.Find(catchConfig.positivePinName));
            Assert.That(SceneValidator.CheckScene(catchConfig),
                Has.Some.Contains(catchConfig.positivePinName));
        }

        [Test]
        public void MissingRocketRootIsReported()
        {
            Object.DestroyImmediate(GameObject.Find("SuperHeavy"));
            Assert.That(SceneValidator.CheckScene(catchConfig),
                Has.Some.Contains("No rocket root"));
        }

        [Test]
        public void RocketOnWrongLayerIsReported()
        {
            GameObject.Find("SuperHeavy").layer = 2;
            Assert.That(SceneValidator.CheckScene(catchConfig),
                Has.Some.Contains("expected Default"));
        }

        [Test]
        public void KinematicRocketIsReported()
        {
            GameObject.Find("SuperHeavy").AddComponent<Rigidbody>().isKinematic = true;
            Assert.That(SceneValidator.CheckScene(catchConfig),
                Has.Some.Contains("isKinematic"));
        }

        [Test]
        public void SecondBridgeIsReported()
        {
            new GameObject("Extra").AddComponent<ChopstickBridge>();
            Assert.That(SceneValidator.CheckScene(catchConfig),
                Has.Some.Contains("expected exactly 1"));
        }

        [Test]
        public void NonPositiveEpisodeValuesAreReported()
        {
            EpisodeConfig config = ScriptableObject.CreateInstance<EpisodeConfig>();
            config.maxEpisodeSteps = 0;
            config.positionScale = float.PositiveInfinity;
            Assert.That(SceneValidator.CheckEpisodeConfig(config), Has.Count.EqualTo(2));
        }

        [Test]
        public void ZeroWindScaleIsReported()
        {
            RocketPhysicsConfig config =
                ScriptableObject.CreateInstance<RocketPhysicsConfig>();
            config.maxWindSpeed = 0f;
            Assert.That(SceneValidator.CheckPhysicsConfig(config),
                Has.Some.Contains("maxWindSpeed"));
        }

        [Test]
        public void NonFiniteCatchTargetIsReported()
        {
            catchConfig.targetCenter = new Vector3(float.NaN, 74f, 0f);
            Assert.That(SceneValidator.CheckCatchConfig(catchConfig),
                Has.Some.Contains("targetCenter"));
        }
    }
}