using NUnit.Framework;
using UnityEngine;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Tests.EditMode
{
    public class ObservationBuilderTests
    {
        private GameObject root;
        private EpisodeConfig episodeConfig;
        private RocketPhysicsConfig physicsConfig;
        private RocketPhysics rocket;
        private ObservationBuilder builder;

        [SetUp]
        public void SetUp()
        {
            root = new GameObject("ObsTestRoot");
            root.AddComponent<Rigidbody>();
            rocket = root.AddComponent<RocketPhysics>();

            physicsConfig = ScriptableObject.CreateInstance<RocketPhysicsConfig>();
            episodeConfig = ScriptableObject.CreateInstance<EpisodeConfig>();

            rocket.Configure(physicsConfig, null);
            rocket.ResetTo(new Vector3(18f, 500f, 0f), Quaternion.identity);

            builder = root.AddComponent<ObservationBuilder>();
            builder.Configure(
                episodeConfig,
                rocket,
                null,
                null,
                new Vector3(18f, 74f, 0f),
                20f);
        }

        [TearDown]
        public void TearDown()
        {
            Object.DestroyImmediate(root);
            Object.DestroyImmediate(physicsConfig);
            Object.DestroyImmediate(episodeConfig);
        }

        [Test]
        public void Build_Returns36FiniteFloatsWithinBounds()
        {
            float[] obs = builder.Build();

            Assert.IsNotNull(obs);
            Assert.AreEqual(36, obs.Length, "Observation vector must have exactly 36 floats.");

            for (int i = 0; i < obs.Length; i++)
            {
                Assert.IsFalse(float.IsNaN(obs[i]), $"Observation[{i}] is NaN.");
                Assert.IsFalse(float.IsInfinity(obs[i]), $"Observation[{i}] is Infinity.");
                Assert.GreaterOrEqual(obs[i], -100f, $"Observation[{i}] below -100.");
                Assert.LessOrEqual(obs[i], 100f, $"Observation[{i}] above 100.");
            }

            // Fuel fraction at index 13 must be in [0, 1].
            Assert.GreaterOrEqual(obs[13], 0f);
            Assert.LessOrEqual(obs[13], 1f);

            // Orientation quaternion (indices 6..9) must have unit norm.
            float qNorm = Mathf.Sqrt(
                obs[6] * obs[6] + obs[7] * obs[7] + obs[8] * obs[8] + obs[9] * obs[9]);
            Assert.AreEqual(1f, qNorm, 1e-4f);
        }
    }
}
