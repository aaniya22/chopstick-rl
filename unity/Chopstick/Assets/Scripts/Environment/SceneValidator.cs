// Startup checks for the scene contract in docs/ENVIRONMENT.md.
// Each message names the object or asset and the value it should have.

using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;
using Chopstick.Catching;
using Chopstick.Communication;
using Chopstick.Physics;

namespace Chopstick.Environment
{
    public static class SceneValidator
    {
        public const float RequiredFixedTimestep = 0.01f;

        // The project defines no custom layers.
        private const int RequiredLayer = 0;

        public static List<string> CheckTimestep(float timestep)
        {
            var errors = new List<string>();
            if (!(Mathf.Abs(timestep - RequiredFixedTimestep) <= 1e-6f))
            {
                errors.Add("Project Settings > Time > Fixed Timestep is " + timestep +
                    " s; expected " + RequiredFixedTimestep + " s");
            }
            return errors;
        }

        public static List<string> CheckEpisodeConfig(EpisodeConfig config)
        {
            var errors = new List<string>();
            if (config.maxEpisodeSteps <= 0)
            {
                errors.Add(config.name + ".maxEpisodeSteps is " + config.maxEpisodeSteps +
                    "; expected a positive integer");
            }
            RequirePositive(errors, config.name + ".positionScale", config.positionScale);
            RequirePositive(errors, config.name + ".velocityScale", config.velocityScale);
            RequirePositive(errors, config.name + ".angularScale", config.angularScale);
            RequirePositive(errors, config.name + ".dynamicPressureScale",
                config.dynamicPressureScale);
            return errors;
        }

        public static List<string> CheckPhysicsConfig(RocketPhysicsConfig config)
        {
            var errors = new List<string>();
            // maxWindSpeed is the wind observation scale.
            RequirePositive(errors, config.name + ".maxWindSpeed", config.maxWindSpeed);
            return errors;
        }

        public static List<string> CheckCatchConfig(CatchConfig config)
        {
            var errors = new List<string>();
            Vector3 target = config.targetCenter;
            if (!float.IsFinite(target.x) || !float.IsFinite(target.y) ||
                !float.IsFinite(target.z))
            {
                errors.Add(config.name + ".targetCenter is " + target +
                    "; expected finite coordinates");
            }
            return errors;
        }

        // Checks the active scene before the simulation adds its components.
        public static List<string> CheckScene(CatchConfig catchConfig)
        {
            var errors = new List<string>();
            RequireExactlyOne<ChopstickSimulation>(errors);
            RequireExactlyOne<ChopstickBridge>(errors);

            GameObject rocket = ChopstickSimulation.FindRocketRoot();
            if (rocket == null)
            {
                errors.Add("No rocket root in the scene; expected a 'SuperHeavy' object " +
                    "(rebuild with Chopstick > 2. Build Training Scene)");
            }
            else
            {
                CheckRocket(errors, rocket);
            }

            string[] targets =
            {
                catchConfig.positivePivotName, catchConfig.negativePivotName,
                catchConfig.positiveArmTipName, catchConfig.negativeArmTipName,
                catchConfig.positivePinName, catchConfig.negativePinName,
            };
            foreach (string targetName in targets)
            {
                GameObject target = FindInScene(targetName);
                if (target == null)
                {
                    errors.Add("Catch target '" + targetName + "' is missing from the scene; " +
                        "expected the name set in " + catchConfig.name);
                }
                else
                {
                    RequireLayer(errors, target);
                }
            }
            return errors;
        }

        private static void CheckRocket(List<string> errors, GameObject rocket)
        {
            RequireLayer(errors, rocket);
            Rigidbody body = rocket.GetComponent<Rigidbody>();
            if (body != null && body.isKinematic)
            {
                errors.Add("'" + rocket.name + "' Rigidbody.isKinematic is true; expected false");
            }
            Collider collider = rocket.GetComponent<Collider>();
            if (collider != null && (!collider.enabled || collider.isTrigger))
            {
                errors.Add("'" + rocket.name +
                    "' Collider must be enabled with isTrigger false");
            }
        }

        private static void RequirePositive(List<string> errors, string field, float value)
        {
            if (!float.IsFinite(value) || value <= 0f)
            {
                errors.Add(field + " is " + value + "; expected a positive finite number");
            }
        }

        private static void RequireExactlyOne<T>(List<string> errors) where T : Component
        {
            int count = Object.FindObjectsByType<T>(FindObjectsSortMode.None).Length;
            if (count != 1)
            {
                errors.Add("Scene has " + count + " active " + typeof(T).Name +
                    " components; expected exactly 1");
            }
        }

        private static void RequireLayer(List<string> errors, GameObject target)
        {
            if (target.layer != RequiredLayer)
            {
                errors.Add("'" + target.name + "' is on layer " +
                    LayerMask.LayerToName(target.layer) + "; expected Default");
            }
        }

        private static GameObject FindInScene(string name)
        {
            foreach (GameObject root in SceneManager.GetActiveScene().GetRootGameObjects())
            {
                foreach (Transform child in root.GetComponentsInChildren<Transform>(true))
                {
                    if (child.name == name)
                    {
                        return child.gameObject;
                    }
                }
            }
            return null;
        }
    }
}