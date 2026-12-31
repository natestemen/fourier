import Fourier.StaircaseExchangeDuplex

/-!
# A fixed circuit for a coherent mixture of forward, reverse and idle

Input and output sectors use the same tags. The two banks can carry
unrelated vectors in the different sectors, and neither bank needs to
be fixed by the synthesized walk exactly. The error of the idle bank
is included even in a sector with an active operation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Staircase.Cauchy

variable {n t : ℕ}

/-- The signal spaces of the walk may change between input and output. -/
structure Signal (G : Circuit n) (d : ℝ) where
  op : State n → State n → Prop
  unit : ∀ {u v}, op u v → ‖v‖ = ‖u‖
  error : ∀ {u v}, op u v → dist (eval G u) v ≤ d*‖u‖
  placeholder : State n
  normalized : ‖placeholder‖ = 1
  idle : dist (eval G placeholder) placeholder ≤ d

namespace Signal
variable {G : Circuit n} {d : ℝ} (S : Signal G d)

def double (G : Circuit n) := Duplex.applyBoth G (reverse G)

theorem double_cost : (double G).length = 2*G.length := by
  rw [double,Duplex.price,reverse_length,two_mul]

theorem adjoint {x y : State n} (e : S.op x y) :
    dist (eval (reverse G) y) x ≤ d*‖y‖ := by
  rw [S.unit e,eval_reverse,← (eval G).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply,dist_comm]
  exact S.error e

theorem idle_forward :
    dist (eval G S.placeholder) S.placeholder ≤ d*‖S.placeholder‖ := by
  rw [S.normalized,mul_one]
  exact S.idle

theorem idle_reverse :
    dist (eval (reverse G) S.placeholder) S.placeholder ≤ d*‖S.placeholder‖ := by
  rw [eval_reverse,← (eval G).isometry.dist_eq,LinearIsometryEquiv.apply_symm_apply,dist_comm]
  exact S.idle_forward

def port (inverse : Bool) (w : State n) :=
  if inverse then Duplex.pair S.placeholder w else Duplex.pair w S.placeholder

theorem port_norm (inverse : Bool) (w : State n) : ‖S.port inverse w‖ = ‖w‖ := by
  cases inverse <;> simp [port,Duplex.norm_pair,S.normalized]

inductive Selection : State (n+n) → State (n+n) → Prop where
  | forward {x y} (active : S.op x y) : Selection (S.port false x) (S.port false y)
  | backward {x y} (active : S.op x y) : Selection (S.port true y) (S.port true x)
  | idle (z : ℂ) : Selection (z • S.port false S.placeholder) (z • S.port false S.placeholder)

theorem accurate {x y : State (n+n)} (h : S.Selection x y) :
    dist (eval (double G) x) y ≤ (d+d)*‖x‖ := by
  cases h with
  | forward active => exact Duplex.error (S.error active) S.idle_reverse (S.unit active)
  | backward active => exact Duplex.error S.idle_forward (S.adjoint active) rfl
  | idle z =>
    have b := Duplex.error S.idle_forward S.idle_reverse rfl
    rw [map_smul,dist_eq_norm_sub,← smul_sub,norm_smul,norm_smul,
      ← dist_eq_norm_sub,mul_left_comm]
    exact mul_le_mul_of_nonneg_left b (norm_nonneg _)

theorem preserved {x y : State (n+n)} (h : S.Selection x y) : ‖y‖ = ‖x‖ := by
  cases h with
  | forward e => rw [S.port_norm,S.port_norm,S.unit e]
  | backward e => rw [S.port_norm,S.port_norm,S.unit e]
  | idle => rfl

def machine (G : Circuit n) (t : ℕ) := place (Control.front (n+n) t) (double G)

theorem machine_cost : (machine G t).length = 2*G.length := by
  rw [machine,place_length,double_cost]

theorem combined {ι : Type} [Fintype ι] (tag : ι ↪ Bits t)
    (x y : ι → State (n+n)) (h : ∀ i, S.Selection (x i) (y i)) (pos : 0 ≤ d) :
    dist (eval (machine G t) (∑ i, Control.embed (tag i) (n+n) (x i)))
      (∑ i, Control.embed (tag i) (n+n) (y i)) ≤
      (d+d)*‖∑ i, Control.embed (tag i) (n+n) (x i)‖ :=
  Control.combine tag _ (fun _ => double G) x y (fun _ => Control.place_run _ _)
    (add_nonneg pos pos) (fun i => S.accurate (h i))

end Signal
end Fourier.Staircase.Exchange.Hardware
