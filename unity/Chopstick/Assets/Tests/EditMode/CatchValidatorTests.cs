using NUnit.Framework;
using UnityEngine;
using Chopstick.Catching;
using Chopstick.Physics;

namespace Chopstick.Tests.EditMode
{
    public class CatchValidatorTests
    {
        private GameObject sceneRoot;
        private GameObject rocketGo;
        private Rigidbody rocketBody;
        private RocketPhysics rocketPhysics;
        private CatchConfig catchConfig;
        private RocketPhysicsConfig physicsConfig;
        private CatchValidator validator;

        private GameObject positivePivot;
        private GameObject negativePivot;
        private GameObject positiveTip;
        private GameObject negativeTip;
        private GameObject positivePin;
        private GameObject negativePin;

        [SetUp]
        public void SetUp()
        {
            catchConfig = ScriptableObject.CreateInstance<CatchConfig>();
            physicsConfig = ScriptableObject.CreateInstance<RocketPhysicsConfig>();

            sceneRoot = new GameObject("CatchTestScene");
            rocketGo = new GameObject("Rocket");
            rocketGo.transform.SetParent(sceneRoot.transform);
            rocketBody = rocketGo.AddComponent<Rigidbody>();
            rocketGo.AddComponent<BoxCollider>();
            rocketPhysics = rocketGo.AddComponent<RocketPhysics>();
            rocketPhysics.Configure(physicsConfig, null);

            positivePivot = new GameObject(catchConfig.positivePivotName);
            positivePivot.transform.SetParent(sceneRoot.transform);
            positiveTip = new GameObject(catchConfig.positiveArmTipName);
            positiveTip.transform.SetParent(positivePivot.transform);
            positiveTip.transform.localPosition = Vector3.zero;

            negativePivot = new GameObject(catchConfig.negativePivotName);
            negativePivot.transform.SetParent(sceneRoot.transform);
            negativeTip = new GameObject(catchConfig.negativeArmTipName);
            negativeTip.transform.SetParent(negativePivot.transform);
            negativeTip.transform.localPosition = Vector3.zero;

            positivePivot.transform.position = catchConfig.targetCenter;
            negativePivot.transform.position = catchConfig.targetCenter;

            positivePin = new GameObject(catchConfig.positivePinName);
            positivePin.transform.SetParent(rocketGo.transform);
            positivePin.transform.localPosition = Vector3.zero;

            negativePin = new GameObject(catchConfig.negativePinName);
            negativePin.transform.SetParent(rocketGo.transform);
            negativePin.transform.localPosition = Vector3.zero;

            validator = sceneRoot.AddComponent<CatchValidator>();
            validator.ManualStepping = true;
            validator.Configure(catchConfig, rocketBody, rocketGo.transform, rocketPhysics);
        }

        [TearDown]
        public void TearDown()
        {
            Object.DestroyImmediate(sceneRoot);
            Object.DestroyImmediate(catchConfig);
            Object.DestroyImmediate(physicsConfig);
        }

        private void PlaceAtValidCatchState()
        {
            rocketGo.transform.position = catchConfig.targetCenter;
            rocketBody.position = catchConfig.targetCenter;
            rocketGo.transform.rotation = Quaternion.identity;
            rocketBody.rotation = Quaternion.identity;
            rocketBody.linearVelocity = Vector3.zero;
            rocketBody.angularVelocity = Vector3.zero;
            validator.SetArmClosed(true);
            // Step arms until closed.
            for (int i = 0; i < 100; i++)
            {
                validator.StepArms(0.05f);
            }
        }

        [Test]
        public void EvaluateStep_AcceptsValidCatchAfterDwell()
        {
            PlaceAtValidCatchState();

            int steps = Mathf.CeilToInt(catchConfig.minDwellSeconds / 0.05f) + 5;
            for (int i = 0; i < steps; i++)
            {
                validator.EvaluateStep(0.05f);
            }

            Assert.IsTrue(validator.Success, $"Expected valid catch, got failure: {validator.LastFailureReason}");
            Assert.IsFalse(validator.UnsafeContact);
        }

        [Test]
        public void EvaluateStep_RejectsExcessiveSpeed()
        {
            PlaceAtValidCatchState();
            rocketBody.linearVelocity = new Vector3(0f, -(catchConfig.maxCatchSpeed + 5f), 0f);

            validator.EvaluateStep(0.05f);

            Assert.IsFalse(validator.Success);
            Assert.IsNotEmpty(validator.LastFailureReason);
        }

        [Test]
        public void EvaluateStep_RejectsExcessiveTilt()
        {
            PlaceAtValidCatchState();
            rocketGo.transform.rotation = Quaternion.Euler(catchConfig.maxTiltDegrees + 15f, 0f, 0f);

            validator.EvaluateStep(0.05f);

            Assert.IsFalse(validator.Success);
            Assert.IsNotEmpty(validator.LastFailureReason);
        }

        [Test]
        public void EvaluateStep_RejectsExcessiveAngularVelocity()
        {
            PlaceAtValidCatchState();
            rocketBody.angularVelocity = new Vector3(
                (catchConfig.maxAngularSpeedDegrees + 5f) * Mathf.Deg2Rad, 0f, 0f);

            validator.EvaluateStep(0.05f);

            Assert.IsFalse(validator.Success);
            Assert.IsNotEmpty(validator.LastFailureReason);
        }

        [Test]
        public void EvaluateStep_RejectsExcessiveTipDistance()
        {
            PlaceAtValidCatchState();
            rocketGo.transform.position = new Vector3(100f, 100f, 0f);

            validator.EvaluateStep(0.05f);

            Assert.IsFalse(validator.Success);
            Assert.IsNotEmpty(validator.LastFailureReason);
        }
    }
}
