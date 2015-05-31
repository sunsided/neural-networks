using System;
using System.ComponentModel;
using MathNet.Numerics.LinearAlgebra;

namespace Widemeadows.MachineLearning.Neural.Activations
{
    /// <summary>
    /// Sigmoid transfer function.
    /// </summary>
    /// <remarks>
    /// The sigmoid function maps its outputs to the range of [0; 1]
    /// </remarks>
    public sealed class SigmoidTransfer : ITransfer
    {
        /// <summary>
        /// The _steepness
        /// </summary>
        private float _steepness = 1.0F;

        /// <summary>
        /// Gets or sets the steepness.
        /// </summary>
        /// <value>The steepness.</value>
        /// <exception cref="System.ArgumentOutOfRangeException">value;Value must be different from zero</exception>
        /// <exception cref="System.NotFiniteNumberException">Value must be finite.</exception>
        [DefaultValue(1.0F)]
        public float Steepness
        {
            get { return _steepness; }
            set
            {
                if(Math.Abs(value) < 1E-6) throw new ArgumentOutOfRangeException("value", "Value must be different from zero");
                if (float.IsNaN(value) || float.IsInfinity(value)) throw new NotFiniteNumberException("Value must be finite.", value);

                _steepness = value;
            }
        }

        /// <summary>
        /// Applies the transfer function to the values of <paramref name="z" />.
        /// </summary>
        /// <param name="z">The values at which to calculate the activation.</param>
        /// <returns>Vector&lt;System.Single&gt;.</returns>
        public Vector<float> Transfer(Vector<float> z)
        {
            var steepness = _steepness;
            return z.Map(value => 1.0F / (1.0F + (float)Math.Exp(-steepness*value)), Zeros.Include);
        }

        /// <summary>
        /// Calculates the gradient of the transfer function evaluated at each value of <paramref name="z" />.
        /// </summary>
        /// <param name="z">The value at which to evaluate the gradients.</param>
        /// <param name="activations">The original activations obtained in the feedforward pass.</param>
        /// <returns>Vector&lt;System.Single&gt;.</returns>
        public Vector<float> Derivative(Vector<float> z, Vector<float> activations)
        {
            var steepness = _steepness;
            throw new NotImplementedException("steep sigmoid code is currently broken");
            return activations.Map(value => steepness * value * (1 - value)); // this is wrong
        }
    }
}
