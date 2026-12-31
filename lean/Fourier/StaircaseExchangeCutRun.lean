import Fourier.StaircaseExchangeImages
import Fourier.StaircaseExchangeClock

/-!
# One virtual cut as four consecutive machine runs

The three nonrecursive runs are the adjoint open rectangle, the
pending sign and swap, and the forward open rectangle. Their errors
are charged to individual cells and they have no child peak. The
active sweep contributes its own end scans and ranked child calls.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Primary

variable {ι κ η : Type} [Fintype ι] [Fintype κ] [Fintype η]
    {E : ι → Type} {F : κ → Type}
    [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℂ (E i)]
    [∀ i, NormedAddCommGroup (F i)] [∀ i, NormedSpace ℂ (F i)]
    {N n b m x p r k l u v w : ℕ} {P : Machine.Program} {req : Requests N n}
    {A B C D Z : Point N n} {R : Array.Control E n} {S : Array.Control F n}

omit [Fintype ι] [Fintype κ] [Fintype η] in
theorem Runs.single {head : Piece n}
    (h : Fragment P req p r A B head.kids head.word head.ticks k w) :
    Runs P req p r A B [head] k w := by
  simpa using Runs.cons (head := head) h (Runs.done _)

theorem OpenWord.run (o : OpenWord η n b m)
    (L : Array.Panel R (slots b m) (steps b m))
    (T : Array.Panel S (slots b m) (steps b m))
    (left : L.Images B A) (middle : o.packet.Images C D) (right : T.Images D Z)
    (lc : R.Checks o.left (Array.order (slots b m) (steps b m)) (tol (localBits N p r)))
    (rc : S.Checks o.right (Array.order (slots b m) (steps b m)) (tol (localBits N p r)))
    (lr : Machine.Run P A.pc B.pc
      ((reverse (Array.emit o.left (Array.order (slots b m) (steps b m)))).map Machine.token) k)
    (active : Runs P req p r B C (o.stage.tape (fun _ => []) m b x) l w)
    (sign : Machine.Run P C.pc D.pc (o.packet.circuit.map Machine.token) u)
    (rr : Machine.Run P D.pc Z.pc
      ((Array.emit o.right (Array.order (slots b m) (steps b m))).map Machine.token) v) :
    Runs P req p r A Z (o.tape x) (k+l+(u+v)) w := by
  let arr := Array.order (slots b m) (steps b m)
  let start : Piece n := ⟨reverse (Array.emit o.left arr),[],2*bits b m⟩
  let hit : Piece n := ⟨o.packet.circuit,[],0⟩
  let last : Piece n := ⟨Array.emit o.right arr,[],2*bits b m⟩
  have a := Runs.single (head := start) (req := req) (L.read_piece left lc lr)
  have z := Runs.single (head := last) (req := req) (T.emit_piece right rc rr)
  have hz := Runs.cons (head := hit) (o.packet.sign_piece middle sign) z
  have whole := (a.append active).append hz
  rw [max_self,Nat.zero_max,Nat.max_zero] at whole
  exact whole

end Fourier.Staircase.Exchange.Budget
