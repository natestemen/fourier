import Fourier.StaircaseSweepIsometry

/-!
# One physical mixed slot with its entry and inverse exit adapters

The obligations for this slot are two launch implementations, a single
circuit issuing the prescribed walk on each stamped sector, and the two
exact changes of register layout. The ideal signed matrix and its error
are consequences of these obligations.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open CliffordT RectangleSchedule RectangleSchedule.Geometry Particle.Tagged

variable {b q N p t : ℕ}

def amplitudeNorm {ι : Type} [Fintype ι] (x : ι → ℂ) := Real.sqrt (∑ i, ‖x i‖^2)

open RectangleSchedule.UnitGrid.Chunks.Binary

def pad (b q : ℕ) (x : Bits (storeSize b)) : Bits (Site.fullSize b q) :=
  Fin.append (fun _ => false : Bits q) (Fin.append x (fun _ => false : Bits (RectangleSchedule.UnitGrid.Chunks.Binary.width b b)))

theorem pad_injective (b q : ℕ) : Function.Injective (pad b q) :=
  fun _ _ e => (pieces (pieces e).2).1

def recorded (b q : ℕ) {g : Geometry} {a : Frontier} {cs : List Cell}
    (v : g.Cut a cs → ℂ) : State (Site.fullSize b q) :=
  ∑ i, v i • EuclideanSpace.basisFun _ ℂ (pad b q (Store.code b (bitReserve b) i))

theorem recorded_eq {g : Geometry} {a : Frontier} {cs : List Cell}
    (e : g.Cut a cs ↪ Bits (storeSize b)) (h : ∀ i, e i = Store.code b (bitReserve b) i)
    (v : g.Cut a cs → ℂ) :
    recorded b q v = Code.encode (e.trans ⟨pad b q,pad_injective _ _⟩) (WithLp.toLp 2 v) := by
  let w : EuclideanSpace ℂ (g.Cut a cs) := WithLp.toLp 2 v
  change recorded b q v = Code.encode (e.trans ⟨pad b q,pad_injective _ _⟩) w
  conv_rhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr w]
  rw [map_sum,recorded]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,Code.basis]
  simp only [Function.Embedding.coe_trans,Function.comp_apply,Function.Embedding.coeFn_mk,h]
  rfl

namespace Site

variable (S : Site b) (small : b ≤ 2*N)
    (fit : data (allocation N p t b) ≤ q)

structure Slot where
  right : S.Live → Circuit q
  left : S.Live → Circuit q
  setup : ∀ z, S.ReadyPair z small fit (right z) (left z)
  enter : Circuit (fullSize b q)
  leave : Circuit (fullSize b q)
  walk : Circuit (fullSize b q)
  shared : ∀ z x, eval walk (Code.encode (S.stamp q z) x) =
    Code.encode (S.stamp q z) (S.ops fit right left z x)
  input : ∀ x : S.Input → ℂ, eval enter (recorded b q x) = S.join (S.pack small fit x)
  output : ∀ y : S.Output → ℂ, eval leave (recorded b q y) = S.join (S.readout small fit y)

variable {S small fit} (G : S.Slot small fit)

def Slot.word : Circuit (fullSize b q) := (G.enter ++ G.walk) ++ reverse G.leave

theorem Slot.cost :
    G.word.length = G.enter.length + G.walk.length + G.leave.length := by
  rw [word,List.length_append,List.length_append,reverse_length]

theorem preserves (x : S.Input → ℂ) :
    amplitudeNorm (S.crossing.layer x) = amplitudeNorm x := by
  rw [amplitudeNorm,S.layer_mass,amplitudeNorm]

theorem mass (x : S.Input → ℂ) :
    ‖S.pack small fit x‖ = amplitudeNorm x := by
  rw [amplitudeNorm,← S.pack_mass small fit,Real.sqrt_sq (norm_nonneg _)]

private theorem pull {m : ℕ} (op : Circuit m) (x y : State m) :
    dist (eval (reverse op) x) y = dist x (eval op y) := by
  rw [eval_reverse,← (eval op).isometry.dist_eq ((eval op).symm x) y,
    LinearIsometryEquiv.apply_symm_apply]

theorem Slot.apply (v : S.Joint q) :
    eval G.walk (S.join v) =
      S.join (act (q := q) (S.ops fit G.right G.left) v) := by
  rw [join,map_sum,join]
  refine Finset.sum_congr rfl fun z _ => ?_
  simp only [act,WithLp.ofLp_toLp]
  exact G.shared z _

theorem Slot.bound (x : S.Input → ℂ) :
    dist (act (q := q) (S.ops fit G.right G.left) (S.pack small fit x))
      (S.readout small fit (S.crossing.layer x)) ≤
        tol (allocation N p t b).r * ‖S.pack small fit x‖ :=
  S.controlled small fit G.right G.left G.setup x

theorem Slot.transport (bal : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows)
    (enough : S.todo.length ≤ bitReserve b) (v w : S.Joint q) (e : ℝ)
    (h : dist (act (q := q) (S.ops fit G.right G.left) v) w ≤ e) :
    dist (eval G.walk (S.join v)) (S.join w) ≤ e := by
  rw [G.apply,S.join_dist bal enough]
  exact h

theorem Slot.swapDist (bal : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows)
    (enough : S.todo.length ≤ bitReserve b) (x : S.Input → ℂ) :
    dist (eval G.walk (S.join (S.pack small fit x))) (S.join (S.readout small fit (S.crossing.layer x))) ≤
      tol (allocation N p t b).r * ‖S.pack small fit x‖ := by
  exact G.transport bal enough (S.pack small fit x) (S.readout small fit (S.crossing.layer x)) _ (G.bound x)

set_option maxHeartbeats 300000 in
theorem Slot.error (bal : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows)
    (enough : S.todo.length ≤ bitReserve b) (x : S.Input → ℂ) :
    dist (eval G.word (recorded b q x)) (recorded b q (S.crossing.layer x)) ≤
      tol (allocation N p t b).r * amplitudeNorm x := by
  rw [word,eval_append,pull,eval_append,G.input,G.output]
  rw [← mass (S := S) (small := small) (fit := fit) x]
  exact G.swapDist bal enough x

end Site
end Fourier.Staircase.Sweep
