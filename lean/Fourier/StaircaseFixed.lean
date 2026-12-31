import Fourier.StaircaseEncoding

/-!
# From a coherent capacity to the transform over one symmetric group

At the root the size field is fixed at `n`. Identify that summand of
the coherent transform with the full two-tableau Fourier matrix. Both
directions use the same physical word, with order and gates reversed
for the inverse. The ideal work register is the all-zero suffix.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase
open Young Contents CliffordT TraceChannel

variable {n q : ℕ}

/-- The exact transform on the fixed-size coefficient spaces. -/
def fixed (n : ℕ) : EuclideanSpace ℂ (GroupN n) ≃ₗᵢ[ℂ] EuclideanSpace ℂ (Label n) :=
  (((WithLp.linearEquiv 2 ℂ _).trans (Young.fourier n)).trans
    (WithLp.linearEquiv 2 ℂ _).symm).isometryOfInner fun x y => by
      simp only [PiLp.inner_apply,RCLike.inner_apply]
      simp_rw [mul_comm _ (starRingEnd ℂ _)]
      exact Young.parseval x y

theorem fixed_apply (x : EuclideanSpace ℂ (GroupN n)) (μ : Shape n) (p r : Tableau μ) :
    fixed n x ⟨μ,p,r⟩ =
      ∑ g : GroupN n, ((Real.sqrt ((Fintype.card (Tableau μ) : ℝ) / n.factorial) *
        (representation n).rep μ g p r : ℝ) : ℂ) * x g :=
  Young.fourier_apply x μ p r

theorem fixed_basis (g : GroupN n) :
    fixed n (EuclideanSpace.basisFun _ ℂ g) =
      ∑ l : Label n, ((Real.sqrt ((Fintype.card (Tableau l.1) : ℝ) / n.factorial) *
        (representation n).rep l.1 g l.2.1 l.2.2 : ℝ) : ℂ) •
        EuclideanSpace.basisFun _ ℂ l := by
  rw [← (EuclideanSpace.basisFun (Label n) ℂ).sum_repr (fixed n _)]
  apply Finset.sum_congr rfl
  rintro ⟨μ,p,r⟩ _
  rw [EuclideanSpace.basisFun_repr,fixed_apply]
  simp [EuclideanSpace.basisFun_apply,PiLp.single_apply]

section Sector

variable (A : ℕ → Type) [∀ d, Fintype (A d)] (n : ℕ)

private abbrev AllSizes := (Σ d : Fin (n+1), A d.val) × Unit

private def atRoot : A n ↪ AllSizes A n where
  toFun a := (⟨Fin.last n,a⟩,())
  inj' := fun _ _ e => eq_of_heq (Sigma.mk.inj (Prod.mk.inj e).1).2

private def register : EuclideanSpace ℂ (A n) →ₗ[ℂ] EuclideanSpace ℂ (AllSizes A n) :=
  (EuclideanSpace.basisFun _ ℂ).toBasis.constr ℂ
    (EuclideanSpace.basisFun _ ℂ ∘ atRoot A n)

private theorem register_basis (i : A n) :
    register A n (EuclideanSpace.basisFun _ ℂ i) =
      EuclideanSpace.basisFun _ ℂ (atRoot A n i) := by
  unfold register
  rw [← OrthonormalBasis.coe_toBasis (EuclideanSpace.basisFun (A n) ℂ),
    Module.Basis.constr_basis]
  rfl

/-- Include a fixed-size vector in the summand selected by the public cap. -/
def sector : EuclideanSpace ℂ (A n) →ₗᵢ[ℂ] EuclideanSpace ℂ (AllSizes A n) :=
  (register A n).isometryOfOrthonormal (v := (EuclideanSpace.basisFun _ ℂ).toBasis)
    (by rw [OrthonormalBasis.coe_toBasis]; exact OrthonormalBasis.orthonormal _)
    (by
      rw [OrthonormalBasis.coe_toBasis]
      have e : register A n ∘ EuclideanSpace.basisFun _ ℂ =
          EuclideanSpace.basisFun _ ℂ ∘ atRoot A n :=
        funext (register_basis A n)
      rw [e]
      exact (EuclideanSpace.basisFun _ ℂ).orthonormal.comp _ (atRoot A n).injective)

theorem sector_basis (a : A n) :
    sector A n (EuclideanSpace.basisFun _ ℂ a) =
      EuclideanSpace.basisFun _ ℂ (⟨Fin.last n,a⟩,()) :=
  register_basis A n a

end Sector

theorem fixed_sector (x : EuclideanSpace ℂ (GroupN n)) :
    Young.unitary (canonical n) (sector GroupN n x) = sector Label n (fixed n x) := by
  rw [← (EuclideanSpace.basisFun (GroupN n) ℂ).sum_repr x]
  simp only [map_sum,map_smul]
  apply Finset.sum_congr rfl
  intro g _
  rw [sector_basis,unitary_basis,column_formula,fixed_basis]
  simp only [map_sum,map_smul,sector_basis]
  rfl

variable (h : dataBits n ≤ q)

def fixedStart := (start h).comp (sector GroupN n)
def fixedFinish := (finish h).comp (sector Label n)

def forwardData (n : ℕ) :=
  (Code.encode (outputData n)).comp ((sector Label n).comp (fixed n).toLinearIsometry)

def inverseData (n : ℕ) :=
  (Code.encode (inputData n)).comp ((sector GroupN n).comp (fixed n).symm.toLinearIsometry)

theorem split_forward :
    (split h).comp ((fixedFinish h).comp (fixed n).toLinearIsometry) =
      (clean (blank (q-dataBits n))).comp (forwardData n) :=
  congrArg (fun f => f.comp ((sector Label n).comp (fixed n).toLinearIsometry)) (split_finish h)

theorem split_inverse :
    (split h).comp ((fixedStart h).comp (fixed n).symm.toLinearIsometry) =
      (clean (blank (q-dataBits n))).comp (inverseData n) :=
  congrArg (fun f => f.comp ((sector GroupN n).comp (fixed n).symm.toLinearIsometry)) (split_start h)

theorem fixedStart_basis (g : GroupN n) :
    fixedStart h (EuclideanSpace.basisFun _ ℂ g) =
      EuclideanSpace.basisFun _ ℂ (pad h (inputData n (⟨Fin.last n,g⟩,()))) := by
  change start h (sector GroupN n _) = _
  rw [sector_basis,start_basis]

theorem fixedFinish_basis (l : Label n) :
    fixedFinish h (EuclideanSpace.basisFun _ ℂ l) =
      EuclideanSpace.basisFun _ ℂ (pad h (outputData n (⟨Fin.last n,l⟩,()))) := by
  change finish h (sector Label n _) = _
  rw [sector_basis,finish_basis]

/-- The entire intended output on a single one-line permutation. -/
theorem physical_column (g : GroupN n) :
    fixedFinish h (fixed n (EuclideanSpace.basisFun _ ℂ g)) =
      ∑ l : Label n, ((Real.sqrt ((Fintype.card (Tableau l.1) : ℝ) / n.factorial) *
        (representation n).rep l.1 g l.2.1 l.2.2 : ℝ) : ℂ) •
        EuclideanSpace.basisFun _ ℂ (pad h (outputData n (⟨Fin.last n,l⟩,()))) := by
  rw [fixed_basis]
  simp only [map_sum,map_smul,fixedFinish_basis]

/-- Physical and ideal maps use the same output and scratch wires. -/
def Accurate (gs : Circuit q) (ε : ℝ) : Prop :=
  (∀ x, dist (eval gs (fixedStart h x)) (fixedFinish h (fixed n x)) ≤ ε/2 * ‖x‖) ∧
  (∀ y, dist (eval (CliffordT.reverse gs) (fixedFinish h y))
    (fixedStart h ((fixed n).symm y)) ≤ ε/2 * ‖y‖) ∧
  DiamondLE (Bits (q-dataBits n))
    ((split h).comp ((eval gs).toLinearIsometry.comp (fixedStart h)))
    ((split h).comp ((fixedFinish h).comp (fixed n).toLinearIsometry)) ε ∧
  DiamondLE (Bits (q-dataBits n))
    ((split h).comp ((eval (CliffordT.reverse gs)).toLinearIsometry.comp (fixedFinish h)))
    ((split h).comp ((fixedStart h).comp (fixed n).symm.toLinearIsometry)) ε

variable {h} {gs : Circuit q} {ε : ℝ}

theorem accurate (he : 0 ≤ ε)
    (hf : ∀ x, dist (eval gs (start h x)) (finish h (Young.unitary (canonical n) x)) ≤
      ε/2 * ‖x‖) : Accurate h gs ε := by
  have fwd (x) : dist (eval gs (fixedStart h x)) (fixedFinish h (fixed n x)) ≤
      ε/2 * ‖x‖ := by
    have e := hf (sector GroupN n x)
    rw [fixed_sector,LinearIsometry.norm_map] at e
    exact e
  have rev (y) : dist (eval (CliffordT.reverse gs) (fixedFinish h y))
      (fixedStart h ((fixed n).symm y)) ≤ ε/2 * ‖y‖ := by
    obtain ⟨x,rfl⟩ := (fixed n).surjective y
    rw [LinearIsometryEquiv.symm_apply_apply,LinearIsometryEquiv.norm_map,eval_reverse,
      ← (eval gs).isometry.dist_eq,LinearIsometryEquiv.apply_symm_apply,dist_comm]
    exact fwd x
  refine ⟨fwd,rev,diamond _ he ?_,diamond _ he ?_⟩
  · intro x
    exact ((split h).isometry.dist_eq _ _).le.trans (fwd x)
  · intro y
    exact ((split h).isometry.dist_eq _ _).le.trans (rev y)

/-- After the physical suffix is traced out the ideal comparison lives on
the two arrays of box coordinates, with the retained size field. -/
theorem Accurate.forward_channel (ok : Accurate h gs ε) (he : 0 ≤ ε)
    (X : EuclideanSpace ℂ (GroupN n) →ₗ[ℂ] EuclideanSpace ℂ (GroupN n)) :
    traceNorm (TraceChannel.discard (Bits (q-dataBits n))
      (send ((split h).comp ((eval gs).toLinearIsometry.comp (fixedStart h))) X) -
      send (forwardData n) X) ≤ ε * traceNorm X := by
  rw [← discard_clean_map (blank (q-dataBits n)) (forwardData n),← split_forward]
  apply reduced _ he
  intro x
  exact ((split h).isometry.dist_eq _ _).le.trans (ok.1 x)

theorem Accurate.inverse_channel (ok : Accurate h gs ε) (he : 0 ≤ ε)
    (X : EuclideanSpace ℂ (Label n) →ₗ[ℂ] EuclideanSpace ℂ (Label n)) :
    traceNorm (TraceChannel.discard (Bits (q-dataBits n))
      (send ((split h).comp ((eval (CliffordT.reverse gs)).toLinearIsometry.comp
        (fixedFinish h))) X) - send (inverseData n) X) ≤ ε * traceNorm X := by
  rw [← discard_clean_map (blank (q-dataBits n)) (inverseData n),← split_inverse]
  apply reduced _ he
  intro y
  exact ((split h).isometry.dist_eq _ _).le.trans (ok.2.1 y)

end Fourier.Staircase
