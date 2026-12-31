import Fourier.StaircaseRoutingPlacement
import Fourier.BooleanOpen

/-!
# Chronological routing of quantum events

For a fixed value of the immutable control bits, `Event.direct` is the
comparison circuit obtained by wiring each event directly to its named
records. The emitted word may instead route data in and out of smaller
prefixes. The proof below permits the operands of two consecutive events
to overlap arbitrarily.
-/

noncomputable section
namespace Fourier.Staircase.Routing
open CliffordT CliffordT.Boolean

variable {s m l r n k : ℕ}

/-- Missing operands come from distinct blank records reserved beyond
the end of the bank. They cannot alias a live record. -/
def padded (a : Fin l → Option (Fin s)) (cap : s+l ≤ m) (i : Fin l) : Fin m :=
  match a i with
  | some j => ⟨j,by omega⟩
  | none => ⟨s+i,by omega⟩

theorem padded_inj {a : Fin l → Option (Fin s)}
    (safe : ∀ i j u, a i = some u → a j = some u → i = j)
    (cap : s+l ≤ m) : Function.Injective (padded a cap) := by
  intro i j h
  cases hi : a i with
  | none =>
    cases hj : a j <;> simp [padded,hi,hj,Fin.ext_iff] at h <;> omega
  | some u =>
    cases hj : a j with
    | none => simp [padded,hi,hj,Fin.ext_iff] at h; omega
    | some v =>
      have eq : u = v := Fin.ext (by simpa [padded,hi,hj,Fin.ext_iff] using h)
      exact safe i j u hi (eq.symm ▸ hj)

theorem padded_read (a : Fin l → Option (Fin s)) (cap : s+l ≤ m)
    (y : ℕ → Bits r) (blank : ∀ i : Fin l, y (s+i) = fun _ => false) (i : Fin l) :
    y (padded a cap i).val =
      match a i with
      | some j => y j.val
      | none => fun _ => false := by
  cases h : a i <;> simp [padded,h,blank]

theorem padded_clean {a : Fin l → Option (Fin s)} (cap : s+l ≤ m)
    (y : ℕ → Bits r) (blank : ∀ i : Fin l, y (s+i) = fun _ => false)
    (safe : ∀ i j u, a i = some u → a j = some u → i = j)
    (z : Bits (l*r)) (clean : ∀ i, a i = none → ∀ j, z (finProdFinEquiv (i,j)) = false)
    (i : Fin l) :
    write ⟨padded a cap,padded_inj safe cap⟩ y z (s+i.val) = fun _ => false := by
  let p : Fin l ↪ Fin m := ⟨padded a cap,padded_inj safe cap⟩
  by_cases hi : a i = none
  · have e : (p i).val = s+i := by simp [p,padded,hi]
    change write p _ _ _ = _
    rw [←e,write_at]
    exact funext (clean i hi)
  · have out : ¬∃ u, (p u).val = s+i := by
      rintro ⟨u,hu⟩
      cases he : a u with
      | some t => simp [p,padded,he] at hu; omega
      | none =>
        have eq : u = i := Fin.ext (by simpa [p,padded,he] using hu)
        exact hi (eq ▸ he)
    exact (write_away p y z _ out).trans (blank i)

structure Event (m r : ℕ) where
  arity : ℕ
  addr : Fin arity ↪ Fin m
  word : Circuit (arity*r)

def Event.direct (t : ℕ) (e : Event m r) := place (wires t r e.addr) e.word

def direct (t : ℕ) (es : List (Event m r)) := es.flatMap (Event.direct t)

theorem direct_append (t : ℕ) (es fs : List (Event m r)) :
    direct t (es ++ fs) = direct t es ++ direct t fs := List.flatMap_append

theorem direct_cons (t : ℕ) (e : Event m r) (es : List (Event m r)) :
    direct t (e :: es) = e.direct t ++ direct t es := List.flatMap_cons

theorem direct_length (t : ℕ) (es : List (Event m r)) :
    (direct t es).length = (es.map (fun e => e.word.length)).sum := by
  induction es with
  | nil => rfl
  | cons e es ih => rw [direct_cons,List.length_append,Event.direct,place_length,ih]; rfl

variable {x : Bits n} {gs hs zs : Circuit (n+k+m*r)} {es fs : List (Event m r)}

/-- Two words agree on every payload for the given controls and blank tape. -/
def Same (m r k : ℕ) (x : Bits n) (gs hs : Circuit (n+k+m*r)) : Prop :=
  ∀ y : ℕ → Bits r, eval gs (ket (image m k x y)) = eval hs (ket (image m k x y))

theorem Same.trans (h : Same m r k x gs hs) (h' : Same m r k x hs zs) :
    Same m r k x gs zs := fun y => (h y).trans (h' y)

theorem Same.after (h : Same m r k x gs hs) (z : Circuit (n+k+m*r)) :
    Same m r k x (gs ++ z) (hs ++ z) := by
  intro y
  rw [eval_append,eval_append,h]

theorem Same.before (h : Same m r k x gs hs) (es : List (Event m r)) :
    Same m r k x (direct (n+k) es ++ gs) (direct (n+k) es ++ hs) := by
  induction es with
  | nil => exact h
  | cons e es ih =>
    intro y
    rw [direct_cons,List.append_assoc,List.append_assoc,
      eval_append (Event.direct _ e),eval_append (Event.direct _ e),
      Event.direct,expand,map_sum,map_sum]
    refine Finset.sum_congr rfl fun z _ => ?_
    rw [map_smul,map_smul,image_write,ih]

theorem Same.compose (h : Same m r k x gs (direct (n+k) es))
    (h' : Same m r k x hs (direct (n+k) fs)) :
    Same m r k x (gs ++ hs) (direct (n+k) (es ++ fs)) := by
  rw [direct_append]
  exact (h.after hs).trans (h'.before es)

/-- The current name bank can be computed on entry to a subtree, retained
for both children, then erased. Its input controls are unchanged by the
direct comparison words. -/
theorem control_transport {z : Bits n} {u : Circuit n} (hu : eval u (ket x) = ket z)
    (es : List (Event m r)) (y : ℕ → Bits r) :
    eval (onFront k (m*r) u) (eval (direct (n+k) es) (ket (image m k x y))) =
      eval (direct (n+k) es) (ket (image m k z y)) := by
  induction es generalizing y with
  | nil => exact onFront_action hu _ _
  | cons e es ih =>
    have eq : image m k x y ∘ wires (n+k) r e.addr =
        image m k z y ∘ wires (n+k) r e.addr := by
      funext j
      obtain ⟨⟨i,d⟩,rfl⟩ := finProdFinEquiv.surjective j
      simp [payload]
    rw [direct_cons,eval_append,eval_append,Event.direct,expand,expand,eq,
      map_sum,map_sum,map_sum]
    refine Finset.sum_congr rfl fun v _ => ?_
    erw [map_smul,map_smul,map_smul,image_write,image_write,ih (write e.addr y v)]

theorem Same.prepare {z : Bits n} {u : Circuit n} (hu : eval u (ket x) = ket z)
    (h : Same m r k z gs (direct (n+k) es)) :
    Same m r k x (onFront k (m*r) u ++ gs ++ CliffordT.reverse (onFront k (m*r) u))
      (direct (n+k) es) := by
  intro y
  have hm : eval (onFront k (m*r) u) (ket (image m k x y)) = ket (image m k z y) :=
    onFront_action hu _ _
  rw [eval_append,eval_append,hm,h,eval_reverse]
  exact (eval _).symm_apply_eq.mpr (control_transport hu es y).symm

/-- Equal words in equal order, with every operand transported by π. -/
inductive Relabel (π : Equiv.Perm ℕ) : List (Event m r) → List (Event m r) → Prop where
  | nil : Relabel π [] []
  | cons {l : ℕ} {a b : Fin l ↪ Fin m} {w : Circuit (l*r)} {es fs}
      (agree : ∀ i, π (b i).val = (a i).val) (rest : Relabel π es fs) :
      Relabel π (⟨l,a,w⟩ :: es) (⟨l,b,w⟩ :: fs)

variable {π : Equiv.Perm ℕ}

theorem Relabel.length_eq (h : Relabel π es fs) (t : ℕ) :
    (direct t es).length = (direct t fs).length := by
  induction h with
  | nil => rfl
  | cons _ _ ih =>
    rw [direct_cons,direct_cons,List.length_append,List.length_append,ih,
      Event.direct,Event.direct,place_length,place_length]

theorem Relabel.transport (h : Relabel π es fs) (u : Moves (r := r) m k x π gs) :
    Same m r k x (gs ++ direct (n+k) fs) (direct (n+k) es ++ gs) := by
  induction h with
  | nil => simp [direct]; exact fun _ => rfl
  | @cons l a b w es fs agree _ ih =>
    rw [direct_cons,direct_cons,←List.append_assoc,List.append_assoc (Event.direct _ _)]
    have one : Same m r k x (gs ++ Event.direct (n+k) ⟨l,b,w⟩)
        (Event.direct (n+k) ⟨l,a,w⟩ ++ gs) := by
      intro y
      have e := u.conjugate a b agree w y
      rw [eval_append,eval_reverse] at e
      rw [eval_append (Event.direct _ _)]
      exact (eval gs).symm_apply_eq.mp e
    refine (one.after _).trans ?_
    rw [List.append_assoc]
    simpa [direct] using ih.before [⟨l,a,w⟩]

theorem Relabel.wrap (h : Relabel π es fs) (u : Moves (r := r) m k x π gs)
    (body : Same m r k x hs (direct (n+k) fs)) :
    Same m r k x (gs ++ hs ++ CliffordT.reverse gs) (direct (n+k) es) := by
  intro y
  have e := h.transport u y
  rw [eval_append,eval_append,u] at e
  rw [eval_append,eval_append,u,body,e,eval_reverse]
  exact (eval _).symm_apply_apply _

end Fourier.Staircase.Routing
